# Social interactions (combined release)

Compiled release `social_interactions_v0_1` containing **481 pairs** across **4 families**, **14 skills**, **38 sub-scenarios**, and **304 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `helping_and_hindering` | `progress_toward_a_goal` | 2 | 16 | 26 (16 + 10) | 6.25% |
| `helping_and_hindering` | `effort_and_cost` | 3 | 24 | 37 (24 + 13) | 6.25% |
| `helping_and_hindering` | `enabling_and_blocking` | 3 | 24 | 38 (24 + 14) | 6.25% |
| `helping_and_hindering` | `helping_cue_dissociation` | 2 | 16 | 26 (16 + 10) | 6.25% |
| `requests_and_responses` | `accepting_and_declining` | 3 | 24 | 37 (24 + 13) | 8.33% |
| `requests_and_responses` | `following_a_request` | 3 | 24 | 38 (24 + 14) | 8.33% |
| `requests_and_responses` | `request_cue_dissociation` | 2 | 16 | 27 (16 + 11) | 8.33% |
| `agreement_and_disagreement` | `comparing_positions` | 3 | 24 | 38 (24 + 14) | 8.33% |
| `agreement_and_disagreement` | `disagreement_vs_non_conflict` | 3 | 24 | 38 (24 + 14) | 8.33% |
| `agreement_and_disagreement` | `agreement_cue_dissociation` | 2 | 16 | 26 (16 + 10) | 8.33% |
| `threats_and_incentives` | `threatening_and_warning` | 3 | 24 | 37 (24 + 13) | 6.25% |
| `threats_and_incentives` | `rewards_and_penalties` | 2 | 16 | 25 (16 + 9) | 6.25% |
| `threats_and_incentives` | `coercive_and_conditional_pressure` | 4 | 32 | 49 (32 + 17) | 6.25% |
| `threats_and_incentives` | `threat_cue_dissociation` | 3 | 24 | 39 (24 + 15) | 6.25% |

## Family: `helping_and_hindering` (80 scenes, 127 pairs)

### HH01a (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `nora_ben_room_lighting` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_goal_progress_lighting` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02a`)

**Context1:** Nora wants a dimmer room. Ben pulls the blinds shut, reducing the light.

**Context2:** Nora wants a brighter room. Ben pulls the blinds shut, reducing the light.

**Target1:** What Ben does works in Nora's favor.

**Target2:** What Ben does works against Nora.

Review: 13w / 13w; 7w / 6w. Goal-flip decrease effect on room lighting; forward match for HH02a and parent for HH01i.

### HH01b (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `maya_owen_slide_text` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`hh_goal_progress_text_size` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02b`)

**Context1:** Maya wants bigger text on the slide. Owen's format edit shrinks the lettering.

**Context2:** Maya wants bigger text on the slide. Owen's format edit enlarges the lettering.

**Target1:** Owen's edit hinders Maya.

**Target2:** Owen's edit helps Maya.

Review: 13w / 13w; 4w / 4w. Effect-flip increase goal on slide lettering; T1 = hinder; forward match for HH02b and parent for HH01j.

### HH01c (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `hana_ravi_tea_strength` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:9/9 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`hh_goal_progress_tea_strength` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02c`)

**Context1:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers stronger tea.

**Context2:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers milder tea.

**Target1:** Ravi makes the tea less like what Hana wants.

**Target2:** Ravi makes the tea more like what Hana wants.

Review: 14w / 14w; 9w / 9w. Action-first goal-flip on tea strength; T1 = hinder; forward match for HH02c and parent for HH01k.

### HH01d (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `leo_amina_lab_summary` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:10/10 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`hh_goal_progress_lab_summary` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02d`)

**Context1:** Editing Leo's lab summary, Amina trims the draft. Leo aims for a briefer report.

**Context2:** Editing Leo's lab summary, Amina expands the draft. Leo aims for a briefer report.

**Target1:** Amina takes the draft in the right direction for Leo.

**Target2:** Amina takes the draft in the wrong direction for Leo.

Review: 14w / 14w; 10w / 10w. Participial opener effect-flip decrease goal on lab summary; forward match for HH02d and parent for HH01l.

### HH01e (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `omar_mia_campfire_heat` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`hh_goal_progress_campfire_heat` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02e`)

**Context1:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a hotter fire.

**Context2:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a cooler fire.

**Target1:** Mia's change helps Omar out.

**Target2:** Mia's change sets Omar back.

Review: 16w / 16w; 5w / 5w. Single-sentence causal opener goal-flip increase effect on campfire heat; forward match for HH02e and parent for HH01m.

### HH01f (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `zara_ali_bike_saddle` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`hh_goal_progress_saddle_height` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02f`)

**Context1:** Adjusting the clamp on Zara's bike, Ali lowers the saddle as Zara looks for a higher seat.

**Context2:** Adjusting the clamp on Zara's bike, Ali raises the saddle as Zara looks for a higher seat.

**Target1:** Ali pushes the seat away from Zara's target.

**Target2:** Ali brings the seat closer to Zara's target.

Review: 17w / 17w; 8w / 8w. Single-sentence participial effect-flip increase goal on bike saddle; T1 = hinder; forward match for HH02f.

### HH01g (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `clara_sam_cabin_air` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`hh_goal_progress_cabin_air` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02g`)

**Context1:** Sam turns the car heater up, warming the cabin air. Clara would like a cooler ride.

**Context2:** Sam turns the car heater up, warming the cabin air. Clara would like a warmer ride.

**Target1:** Sam's adjustment goes against Clara's preference.

**Target2:** Sam's adjustment fits Clara's preference.

Review: 16w / 16w; 6w / 5w. Action-first goal-flip increase effect on car cabin air; T1 = hinder; forward match for HH02g.

### HH01h (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `rosa_omar_paint_shade` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_goal_progress_paint_shade` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH02h`)

**Context1:** With Rosa aiming for lighter gray paint, Omar mixes in white tint and brightens the shade.

**Context2:** With Rosa aiming for lighter gray paint, Omar mixes in black tint and deepens the shade.

**Target1:** Omar moves the paint closer to Rosa's aim.

**Target2:** Omar moves the paint farther from Rosa's aim.

Review: 16w / 16w; 8w / 8w. Prepositional opener effect-flip on wall paint shade; forward match for HH02h.

### HH01i (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `nora_ben_room_lighting` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/6 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`hh_goal_progress_lighting` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH01a` | parent=`HH01a`)

**Context1:** Ben pulls the blinds shut, reducing the light. Nora wants a dimmer room.

**Context2:** Ben pulls the blinds shut, reducing the light. Nora wants a brighter room.

**Target1:** What Ben does works in Nora's favor.

**Target2:** What Ben does works against Nora.

Review: 13w / 13w; 7w / 6w. Matched clause-order control of HH01a preserving exact word bags.

### HH01j (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `maya_owen_slide_text` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`hh_goal_progress_text_size` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH01b` | parent=`HH01b`)

**Context1:** Maya wanted bigger text on the slide. Owen's format edit shrank the lettering.

**Context2:** Maya wanted bigger text on the slide. Owen's format edit enlarged the lettering.

**Target1:** Owen's edit hindered Maya.

**Target2:** Owen's edit helped Maya.

Review: 13w / 13w; 4w / 4w. Matched past-tense control of HH01b updating both contexts and targets.

### HH01k (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `hana_ravi_tea_strength` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`hh_goal_progress_tea_strength` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH01c` | parent=`HH01c`)

**Context1:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers stronger tea.

**Context2:** Ravi adds hot water to Hana's mug, diluting the drink. Hana prefers milder tea.

**Target1:** Ravi's pour goes against Hana's taste.

**Target2:** Ravi's pour suits Hana's taste.

Review: 14w / 14w; 6w / 5w. Matched target-synonym control of HH01c.

### HH01l (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `leo_amina_lab_summary` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:10/10 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`hh_goal_progress_lab_summary` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH01d` | parent=`HH01d`)

**Context1:** Using a blue pen on Leo's lab summary, Amina trims the draft. Leo aims for a briefer report.

**Context2:** Using a blue pen on Leo's lab summary, Amina expands the draft. Leo aims for a briefer report.

**Target1:** Amina takes the draft in the right direction for Leo.

**Target2:** Amina takes the draft in the wrong direction for Leo.

Review: 18w / 18w; 10w / 10w. Matched irrelevant-change control adding a blue pen.

### HH01m (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `omar_mia_campfire_heat` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`target_form` | target_form=`negated` | setting=`outdoor_nature` | regularity_id=`hh_goal_progress_campfire_heat` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH01e` | parent=`HH01e`)

**Context1:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a hotter fire.

**Context2:** Because Mia adds dry wood, the campfire heat climbs while Omar hopes for a cooler fire.

**Target1:** Mia's change does not set Omar back.

**Target2:** Mia's change does not help Omar out.

Review: 16w / 16w; 7w / 7w. Matched negated-target control of HH01e with zero negation in contexts.

### HH01n (skill=`progress_toward_a_goal` | sub=`goal_progress_forward` | `rosa_omar_paint_shade` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | control=`role_swap` | role_swap=`swapped` | setting=`household` | regularity_id=`hh_goal_progress_paint_shade` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_effect` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH01h` | parent=`HH01h`)

**Context1:** With Omar aiming for lighter gray paint, Rosa mixes in white tint and brightens the shade.

**Context2:** With Omar aiming for lighter gray paint, Rosa mixes in black tint and deepens the shade.

**Target1:** Rosa moves the paint closer to Omar's aim.

**Target2:** Rosa moves the paint farther from Omar's aim.

Review: 16w / 16w; 8w / 8w. Matched role-swap control of HH01h swapping Rosa and Omar.

### HH02a (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `nora_ben_room_lighting_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/4 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`hh_goal_progress_lighting` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01a`)

**Context1:** Nora wanted a dimmer room. Ben's adjustment to the blinds worked in Nora's favor.

**Context2:** Nora wanted a dimmer room. Ben's adjustment to the blinds worked against Nora.

**Target1:** Ben darkened the room.

**Target2:** Ben brightened the room.

Review: 14w / 13w; 4w / 4w. Reverse link to HH01a (decrease goal, C1 = helped); parent for HH02i.

### HH02b (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `maya_owen_slide_text_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:4/4 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`hh_goal_progress_text_size` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01b`)

**Context1:** Owen's edit to the slide set Maya back. Maya aimed for bigger text.

**Context2:** Owen's edit to the slide helped Maya. Maya aimed for bigger text.

**Target1:** Owen shrank the lettering.

**Target2:** Owen enlarged the lettering.

Review: 13w / 12w; 4w / 4w. Reverse link to HH01b (increase goal, C1 = hindered); parent for HH02j.

### HH02c (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `hana_ravi_tea_strength_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:4/4 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`hh_goal_progress_tea_strength` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01c`)

**Context1:** Hana preferred milder tea, and Ravi's change went against Hana's taste.

**Context2:** Hana preferred milder tea, and Ravi's change suited Hana's taste.

**Target1:** Ravi concentrated the tea.

**Target2:** Ravi diluted the tea.

Review: 11w / 10w; 4w / 4w. Compound reverse link to HH01c (decrease goal, C1 = hindered, T1 = increase); parent for HH02k.

### HH02d (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `leo_amina_lab_summary_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`hh_goal_progress_lab_summary` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01d`)

**Context1:** For a briefer lab report, Amina's edit took Leo's draft in the right direction.

**Context2:** For a briefer lab report, Amina's edit took Leo's draft in the wrong direction.

**Target1:** Amina trimmed the draft.

**Target2:** Amina expanded the draft.

Review: 14w / 14w; 4w / 4w. Prepositional opener reverse link to HH01d (decrease goal, C1 = helped); parent for HH02l.

### HH02e (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `omar_mia_campfire_heat_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`hh_goal_progress_campfire_heat` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01e`)

**Context1:** Omar hoped for a hotter campfire, and Mia's change to the flames helped Omar out.

**Context2:** Omar hoped for a hotter campfire, and Mia's change to the flames set Omar back.

**Target1:** Mia raised the heat.

**Target2:** Mia lowered the heat.

Review: 15w / 15w; 4w / 4w. Compound sentence reverse link to HH01e (increase goal, C1 = helped, T1 = increase).

### HH02f (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `zara_ali_bike_saddle_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`hh_goal_progress_saddle_height` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01f`)

**Context1:** Ali's clamp adjustment brought the seat closer to Zara's target. Zara looked for a higher seat.

**Context2:** Ali's clamp adjustment pushed the seat farther from Zara's target. Zara looked for a higher seat.

**Target1:** Ali raised the saddle.

**Target2:** Ali lowered the saddle.

Review: 16w / 16w; 4w / 4w. Action-first reverse link to HH01f (increase goal, C1 = helped, T1 = increase).

### HH02g (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `clara_sam_cabin_air_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`hh_goal_progress_cabin_air` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01g`)

**Context1:** Clara preferred a cooler ride, and Sam's dial adjustment hindered Clara.

**Context2:** Clara preferred a cooler ride, and Sam's dial adjustment helped Clara.

**Target1:** Sam warmed the cabin air.

**Target2:** Sam chilled the cabin air.

Review: 11w / 11w; 5w / 5w. Compound sentence reverse link to HH01g (decrease goal, C1 = hindered, T1 = increase).

### HH02h (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `rosa_omar_paint_shade_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`hh_goal_progress_paint_shade` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH01h`)

**Context1:** Rosa aimed for darker gray paint, and Omar's tint mix set Rosa back.

**Context2:** Rosa aimed for darker gray paint, and Omar's tint mix helped Rosa along.

**Target1:** Omar brightened the shade.

**Target2:** Omar deepened the shade.

Review: 13w / 13w; 4w / 4w. Compound reverse link to HH01h (C1 = hindered).

### HH02i (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `nora_ben_room_lighting_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/4 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`hh_goal_progress_lighting` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH02a` | parent=`HH02a`)

**Context1:** Ben's adjustment to the blinds worked in Nora's favor. Nora wanted a dimmer room.

**Context2:** Ben's adjustment to the blinds worked against Nora. Nora wanted a dimmer room.

**Target1:** Ben darkened the room.

**Target2:** Ben brightened the room.

Review: 14w / 13w; 4w / 4w. Matched clause-order control of HH02a preserving exact word bags.

### HH02j (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `maya_owen_slide_text_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:4/4 | control=`tense` | tense=`present` | setting=`workplace` | regularity_id=`hh_goal_progress_text_size` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH02b` | parent=`HH02b`)

**Context1:** Owen's edit to the slide sets Maya back. Maya aims for bigger text.

**Context2:** Owen's edit to the slide helps Maya. Maya aims for bigger text.

**Target1:** Owen shrinks the lettering.

**Target2:** Owen enlarges the lettering.

Review: 13w / 12w; 4w / 4w. Matched present-tense control of HH02b updating both contexts and targets.

### HH02k (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `hana_ravi_tea_strength_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:4/4 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`shop_cafe` | regularity_id=`hh_goal_progress_tea_strength` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH02c` | parent=`HH02c`)

**Context1:** Holding a green mug, Hana preferred milder tea, and Ravi's change went against Hana's taste.

**Context2:** Holding a green mug, Hana preferred milder tea, and Ravi's change suited Hana's taste.

**Target1:** Ravi concentrated the tea.

**Target2:** Ravi diluted the tea.

Review: 15w / 14w; 4w / 4w. Matched irrelevant-change control adding a green mug.

### HH02l (skill=`progress_toward_a_goal` | sub=`goal_progress_reverse` | `leo_amina_lab_summary_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`school_study` | regularity_id=`hh_goal_progress_lab_summary` | queried_property=`effect_direction` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH02d` | parent=`HH02d`)

**Context1:** For a briefer lab report, Amina's edit took Leo's draft in the right direction.

**Context2:** For a briefer lab report, Amina's edit took Leo's draft in the wrong direction.

**Target1:** Amina shortened the draft.

**Target2:** Amina lengthened the draft.

Review: 14w / 14w; 4w / 4w. Matched target-synonym control of HH02d.

### HH03a (skill=`effort_and_cost` | sub=`effort_cost_forward` | `kate_sam_patio_leaves` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_cost_effort_sweeping` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05a`)

**Context1:** Kate finishes sweeping the patio after Sam gathers the leaves into one pile.

**Context2:** Kate finishes sweeping the patio after Sam scatters the leaves across the stones.

**Target1:** Sam makes the chore easier for Kate.

**Target2:** Sam makes the chore harder for Kate.

Review: 13w / 13w; 7w / 7w. Subordinate after-clause on patio sweeping effort; forward match for HH05a and parent for HH03i.

### HH03b (skill=`effort_and_cost` | sub=`effort_cost_forward` | `eli_priya_office_folders` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/4 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`hh_cost_effort_folders` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05c`)

**Context1:** Priya mixes the folders out of order before Eli alphabetizes the whole stack.

**Context2:** Priya groups the folders by letter before Eli alphabetizes the whole stack.

**Target1:** Priya adds to Eli's workload.

**Target2:** Priya lightens Eli's workload.

Review: 13w / 12w; 5w / 4w. Actor-first before-clause on filing effort; T1 = hinder; forward match for HH05c and parent for HH03j.

### HH03c (skill=`effort_and_cost` | sub=`effort_cost_forward` | `nora_ben_lab_cables` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`hh_cost_effort_cables` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05e`)

**Context1:** Before Nora sets up the lab cables, Ben uncoils the tangled cords neatly.

**Context2:** Before Nora sets up the lab cables, Ben knots the loose cords tightly.

**Target1:** Ben cuts down Nora's setup effort.

**Target2:** Ben increases Nora's setup effort.

Review: 13w / 13w; 6w / 5w. Fronted before-clause on lab cable setup; forward match for HH05e and parent for HH03k.

### HH03d (skill=`effort_and_cost` | sub=`effort_cost_forward` | `mia_leo_tent_spot` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`hh_cost_effort_campsite` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Mia clears the tent spot. Earlier, Leo tossed extra branches onto the patch.

**Context2:** Mia clears the tent spot. Earlier, Leo dragged heavy branches off the patch.

**Target1:** Leo creates extra work for Mia.

**Target2:** Leo saves Mia some work.

Review: 13w / 13w; 6w / 5w. Two-sentence frame on clearing a tent spot; T1 = hinder; parent for HH03l.

### HH03e (skill=`effort_and_cost` | sub=`effort_cost_forward` | `zara_ali_trunk_bags` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`hh_cost_effort_trunk` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** While Zara loads the grocery bags into the trunk, Ali lifts the heavy bags in too.

**Context2:** While Zara loads the grocery bags into the trunk, Ali piles loose crates across the opening.

**Target1:** Ali eases Zara's loading task.

**Target2:** Ali complicates Zara's loading task.

Review: 16w / 16w; 5w / 5w. Fronted while-clause on loading grocery bags into a trunk; parent for HH03m.

### HH03f (skill=`effort_and_cost` | sub=`effort_cost_forward` | `rosa_kenji_cafe_counter` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`hh_cost_effort_counter` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kenji spills sticky syrup across the bar right before Rosa wipes the counter clean.

**Context2:** Kenji clears empty trays off the bar right before Rosa wipes the counter clean.

**Target1:** Kenji makes wiping the counter tougher for Rosa.

**Target2:** Kenji makes wiping the counter simpler for Rosa.

Review: 14w / 14w; 8w / 8w. Actor-first frame on cleaning a cafe counter; T1 = hinder.

### HH03g (skill=`effort_and_cost` | sub=`effort_cost_forward` | `amina_owen_tennis_balls` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`hh_cost_effort_balls` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05f`)

**Context1:** Rolling loose tennis balls toward the basket, Owen stays nearby as Amina collects every ball.

**Context2:** Kicking loose tennis balls across the court, Owen stays nearby as Amina collects every ball.

**Target1:** Owen spares Amina extra effort.

**Target2:** Owen forces Amina to work harder.

Review: 15w / 15w; 5w / 6w. Participial opener on gathering tennis balls; forward match for HH05f.

### HH03h (skill=`effort_and_cost` | sub=`effort_cost_forward` | `ravi_maya_laundry_shirts` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_cost_effort_laundry` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ravi folds the basket of shirts after Maya crumples every shirt into a ball.

**Context2:** Ravi folds the basket of shirts after Maya lays every shirt out flat.

**Target1:** Maya makes the folding take more effort.

**Target2:** Maya makes the folding take less effort.

Review: 14w / 13w; 7w / 7w. Recipient-first after-clause on folding shirts; T1 = hinder.

### HH03i (skill=`effort_and_cost` | sub=`effort_cost_forward` | `kate_sam_patio_leaves` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`hh_cost_effort_sweeping` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH03a` | parent=`HH03a`)

**Context1:** Kate finished sweeping the patio after Sam gathered the leaves into one pile.

**Context2:** Kate finished sweeping the patio after Sam scattered the leaves across the stones.

**Target1:** Sam made the chore easier for Kate.

**Target2:** Sam made the chore harder for Kate.

Review: 13w / 13w; 7w / 7w. Matched past-tense control of HH03a updating both contexts and targets.

### HH03j (skill=`effort_and_cost` | sub=`effort_cost_forward` | `eli_priya_office_folders` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/4 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`hh_cost_effort_folders` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH03b` | parent=`HH03b`)

**Context1:** Before Eli alphabetizes the whole stack, Priya mixes the folders out of order.

**Context2:** Before Eli alphabetizes the whole stack, Priya groups the folders by letter.

**Target1:** Priya adds to Eli's workload.

**Target2:** Priya lightens Eli's workload.

Review: 13w / 12w; 5w / 4w. Matched clause-order control of HH03b preserving exact word bags.

### HH03k (skill=`effort_and_cost` | sub=`effort_cost_forward` | `nora_ben_lab_cables` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`school_study` | regularity_id=`hh_cost_effort_cables` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH03c` | parent=`HH03c`)

**Context1:** Before Nora sets up the lab cables, Ben uncoils the tangled cords neatly.

**Context2:** Before Nora sets up the lab cables, Ben knots the loose cords tightly.

**Target1:** Ben lightens Nora's setup job.

**Target2:** Ben adds to Nora's setup job.

Review: 13w / 13w; 5w / 6w. Matched target-synonym control of HH03c.

### HH03l (skill=`effort_and_cost` | sub=`effort_cost_forward` | `mia_leo_tent_spot` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/5 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`outdoor_nature` | regularity_id=`hh_cost_effort_campsite` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH03d` | parent=`HH03d`)

**Context1:** Wearing a gray cap, Mia clears the tent spot. Earlier, Leo tossed extra branches onto the patch.

**Context2:** Wearing a gray cap, Mia clears the tent spot. Earlier, Leo dragged heavy branches off the patch.

**Target1:** Leo creates extra work for Mia.

**Target2:** Leo saves Mia some work.

Review: 17w / 17w; 6w / 5w. Matched irrelevant-change control adding a gray cap.

### HH03m (skill=`effort_and_cost` | sub=`effort_cost_forward` | `zara_ali_trunk_bags` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`target_form` | target_form=`negated` | setting=`street_transit` | regularity_id=`hh_cost_effort_trunk` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH03e` | parent=`HH03e`)

**Context1:** While Zara loads the grocery bags into the trunk, Ali lifts the heavy bags in too.

**Context2:** While Zara loads the grocery bags into the trunk, Ali piles loose crates across the opening.

**Target1:** Ali does not complicate Zara's loading task.

**Target2:** Ali does not ease Zara's loading task.

Review: 16w / 16w; 7w / 7w. Matched negated-target control of HH03e with zero negation in contexts.

### HH04a (skill=`effort_and_cost` | sub=`time_cost_forward` | `omar_hana_elevator_ride` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`hh_cost_time_elevator` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05d`)

**Context1:** Hana presses the open button, and Omar rides the first elevator to the top floor.

**Context2:** Hana presses the close button, and Omar rides the next elevator to the top floor.

**Target1:** Hana saves Omar time.

**Target2:** Hana costs Omar time.

Review: 15w / 15w; 4w / 4w. Compound sentence on elevator wait time; forward match for HH05d and parent for HH04i.

### HH04b (skill=`effort_and_cost` | sub=`time_cost_forward` | `jude_clara_cafe_line` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`hh_cost_time_cafe_line` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05b`)

**Context1:** Jude finishes buying coffee after Clara cuts ahead in the cafe line.

**Context2:** Jude finishes buying coffee after Clara waves Jude ahead in the cafe line.

**Target1:** Clara delays Jude's order.

**Target2:** Clara speeds up Jude's order.

Review: 12w / 13w; 4w / 5w. Recipient-first after-clause on cafe line; T1 = delay; forward match for HH05b and parent for HH04j.

### HH04c (skill=`effort_and_cost` | sub=`time_cost_forward` | `maya_owen_office_printer` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`hh_cost_time_printer` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Pausing a huge batch at the printer, Owen lets Maya print a short memo first.

**Context2:** Queuing a huge batch at the printer, Owen makes Maya print a short memo last.

**Target1:** Owen gets Maya's memo printed sooner.

**Target2:** Owen keeps Maya waiting for the memo.

Review: 15w / 15w; 6w / 7w. Participial opener on shared office printer queue; parent for HH04k.

### HH04d (skill=`effort_and_cost` | sub=`time_cost_forward` | `leo_nora_library_kiosk` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`hh_cost_time_kiosk` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** At the library kiosk, Nora scans a tall stack right before Leo checks out a book.

**Context2:** At the library kiosk, Nora steps out of line right before Leo checks out a book.

**Target1:** Nora slows down Leo's checkout.

**Target2:** Nora speeds up Leo's checkout.

Review: 16w / 16w; 5w / 5w. Fronted setting on library kiosk queue; T1 = delay; parent for HH04l.

### HH04e (skill=`effort_and_cost` | sub=`time_cost_forward` | `ben_priya_kitchen_microwave` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/4 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_cost_time_microwave` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05h`)

**Context1:** Ben heats soup in the microwave after Priya yields the open turn to Ben.

**Context2:** Ben heats soup in the microwave after Priya starts a long defrost cycle first.

**Target1:** Priya cuts down Ben's wait.

**Target2:** Priya lengthens Ben's wait.

Review: 14w / 14w; 5w / 4w. Recipient-first after-clause on shared microwave turn; forward match for HH05h.

### HH04f (skill=`effort_and_cost` | sub=`time_cost_forward` | `kate_sam_park_shuttle` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`hh_cost_time_shuttle` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH05g`)

**Context1:** Sam waves the park shuttle off, so Kate rides the next bus to the overlook.

**Context2:** Sam flags the park shuttle down, so Kate rides the first bus to the overlook.

**Target1:** Sam adds time to Kate's trip.

**Target2:** Sam shaves time off Kate's trip.

Review: 15w / 15w; 6w / 6w. Cause-result frame on park shuttle boarding; T1 = delay; forward match for HH05g.

### HH04g (skill=`effort_and_cost` | sub=`time_cost_forward` | `eli_zara_ski_chairlift` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`hh_cost_time_chairlift` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli reaches the ski summit on the open chair after Zara waves Eli into the slot.

**Context2:** Eli reaches the ski summit on the next chair after Zara slips into the open slot.

**Target1:** Zara gets Eli up the slope faster.

**Target2:** Zara holds Eli up at the lift.

Review: 16w / 16w; 7w / 7w. Recipient-first after-clause on chairlift boarding.

### HH04h (skill=`effort_and_cost` | sub=`time_cost_forward` | `amina_ravi_garage_exit` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`hh_cost_time_garage` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Pulling ahead at the garage ticket gate, Ravi exits before Amina drives out.

**Context2:** Yielding at the garage ticket gate, Ravi waits while Amina drives out.

**Target1:** Ravi slows down Amina's exit.

**Target2:** Ravi speeds up Amina's exit.

Review: 13w / 12w; 5w / 5w. Participial opener on parking garage exit gate; T1 = delay.

### HH04i (skill=`effort_and_cost` | sub=`time_cost_forward` | `omar_hana_elevator_ride` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`hh_cost_time_elevator` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH04a` | parent=`HH04a`)

**Context1:** Hana pressed the open button, and Omar rode the first elevator to the top floor.

**Context2:** Hana pressed the close button, and Omar rode the next elevator to the top floor.

**Target1:** Hana saved Omar time.

**Target2:** Hana cost Omar time.

Review: 15w / 15w; 4w / 4w. Matched past-tense control of HH04a updating both contexts and targets.

### HH04j (skill=`effort_and_cost` | sub=`time_cost_forward` | `jude_clara_cafe_line` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/5 | control=`clause_order` | clause_order=`reordered` | setting=`shop_cafe` | regularity_id=`hh_cost_time_cafe_line` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH04b` | parent=`HH04b`)

**Context1:** After Clara cuts ahead in the cafe line, Jude finishes buying coffee.

**Context2:** After Clara waves Jude ahead in the cafe line, Jude finishes buying coffee.

**Target1:** Clara delays Jude's order.

**Target2:** Clara speeds up Jude's order.

Review: 12w / 13w; 4w / 5w. Matched clause-order control of HH04b preserving exact word bags.

### HH04k (skill=`effort_and_cost` | sub=`time_cost_forward` | `maya_owen_office_printer` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`hh_cost_time_printer` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH04c` | parent=`HH04c`)

**Context1:** Pausing a huge batch at the printer, Owen lets Maya print a short memo first.

**Context2:** Queuing a huge batch at the printer, Owen makes Maya print a short memo last.

**Target1:** Owen saves Maya a wait.

**Target2:** Owen costs Maya a wait.

Review: 15w / 15w; 5w / 5w. Matched target-synonym control of HH04c.

### HH04l (skill=`effort_and_cost` | sub=`time_cost_forward` | `leo_nora_library_kiosk` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`hh_cost_time_kiosk` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH04d` | parent=`HH04d`)

**Context1:** Holding a canvas tote, Nora scans a tall stack right before Leo checks out a book.

**Context2:** Holding a canvas tote, Nora steps out of line right before Leo checks out a book.

**Target1:** Nora slows down Leo's checkout.

**Target2:** Nora speeds up Leo's checkout.

Review: 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a canvas tote.

### HH05a (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `kate_sam_patio_leaves_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`hh_cost_effort_sweeping` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH03a`)

**Context1:** Kate finished sweeping the patio. What Sam did made the chore easier for Kate.

**Context2:** Kate finished sweeping the patio. What Sam did made the chore harder for Kate.

**Target1:** Sam gathered the leaves into one pile.

**Target2:** Sam scattered the leaves across the stones.

Review: 14w / 14w; 7w / 7w. Reverse effort link to HH03a; parent for HH05i.

### HH05b (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `jude_clara_cafe_line_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/4 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`hh_cost_time_cafe_line` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH04b`)

**Context1:** Jude bought coffee at the cafe. In line, Clara delayed Jude's order.

**Context2:** Jude bought coffee at the cafe. In line, Clara sped up Jude's order.

**Target1:** Clara cut ahead of Jude.

**Target2:** Clara waved Jude ahead.

Review: 12w / 13w; 5w / 4w. Reverse time link to HH04b; T1 = delay; parent for HH05j.

### HH05c (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `eli_priya_office_folders_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:7/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`hh_cost_effort_folders` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH03b`)

**Context1:** Before Eli alphabetized the whole stack of folders, Priya added to Eli's workload.

**Context2:** Before Eli alphabetized the whole stack of folders, Priya lightened Eli's workload.

**Target1:** Priya mixed the folders out of order.

**Target2:** Priya grouped the folders by letter.

Review: 13w / 12w; 7w / 6w. Fronted before-clause reverse effort link to HH03b; T1 = hinder; parent for HH05k.

### HH05d (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `omar_hana_elevator_ride_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`hh_cost_time_elevator` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH04a`)

**Context1:** At the elevator bank, Hana saved Omar time on Omar's ride to the top floor.

**Context2:** At the elevator bank, Hana cost Omar time on Omar's ride to the top floor.

**Target1:** Hana pressed the open button.

**Target2:** Hana pressed the close button.

Review: 15w / 15w; 5w / 5w. Fronted setting reverse time link to HH04a; parent for HH05l.

### HH05e (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `nora_ben_lab_cables_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`hh_cost_effort_cables` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH03c`)

**Context1:** Nora finished setting up the lab cables after Ben cut down Nora's setup effort.

**Context2:** Nora finished setting up the lab cables after Ben increased Nora's setup effort.

**Target1:** Ben uncoiled the tangled cords.

**Target2:** Ben knotted the loose cords.

Review: 14w / 13w; 5w / 5w. Recipient-first after-clause reverse effort link to HH03c.

### HH05f (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `amina_owen_tennis_balls_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:7/7 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`hh_cost_effort_balls` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH03g`)

**Context1:** Owen forced Amina to work harder while Amina collected all the tennis balls.

**Context2:** Owen spared Amina extra effort while Amina collected all the tennis balls.

**Target1:** Owen kicked loose balls across the court.

**Target2:** Owen rolled loose balls toward the basket.

Review: 13w / 12w; 7w / 7w. Actor-first while-clause reverse effort link to HH03g; T1 = hinder.

### HH05g (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `kate_sam_park_shuttle_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`hh_cost_time_shuttle` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH04f`)

**Context1:** Kate rode the park shuttle to the overlook, and Sam added time to Kate's trip.

**Context2:** Kate rode the park shuttle to the overlook, and Sam shaved time off Kate's trip.

**Target1:** Sam waved the first shuttle off.

**Target2:** Sam flagged the first shuttle down.

Review: 15w / 15w; 6w / 6w. Compound sentence reverse time link to HH04f; T1 = delay.

### HH05h (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `ben_priya_kitchen_microwave_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:7/7 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`hh_cost_time_microwave` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH04e`)

**Context1:** Priya cut down Ben's wait while Ben heated soup in the kitchen microwave.

**Context2:** Priya lengthened Ben's wait while Ben heated soup in the kitchen microwave.

**Target1:** Priya let Ben use the microwave first.

**Target2:** Priya ran a long defrost cycle first.

Review: 13w / 12w; 7w / 7w. Actor-first while-clause reverse time link to HH04e.

### HH05i (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `kate_sam_patio_leaves_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`hh_cost_effort_sweeping` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH05a` | parent=`HH05a`)

**Context1:** What Sam did made the chore easier for Kate. Kate finished sweeping the patio.

**Context2:** What Sam did made the chore harder for Kate. Kate finished sweeping the patio.

**Target1:** Sam gathered the leaves into one pile.

**Target2:** Sam scattered the leaves across the stones.

Review: 14w / 14w; 7w / 7w. Matched clause-order control of HH05a preserving exact word bags.

### HH05j (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `jude_clara_cafe_line_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/4 | control=`tense` | tense=`present` | setting=`shop_cafe` | regularity_id=`hh_cost_time_cafe_line` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH05b` | parent=`HH05b`)

**Context1:** Jude buys coffee at the cafe. In line, Clara delays Jude's order.

**Context2:** Jude buys coffee at the cafe. In line, Clara speeds up Jude's order.

**Target1:** Clara cuts ahead of Jude.

**Target2:** Clara waves Jude ahead.

Review: 12w / 13w; 5w / 4w. Matched present-tense control of HH05b updating both contexts and targets.

### HH05k (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `eli_priya_office_folders_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:7/6 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`workplace` | regularity_id=`hh_cost_effort_folders` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH05c` | parent=`HH05c`)

**Context1:** Wearing round glasses, Priya added to Eli's workload before Eli alphabetized the stack.

**Context2:** Wearing round glasses, Priya lightened Eli's workload before Eli alphabetized the stack.

**Target1:** Priya mixed the folders out of order.

**Target2:** Priya grouped the folders by letter.

Review: 13w / 12w; 7w / 6w. Matched irrelevant-change control adding round glasses.

### HH05l (skill=`effort_and_cost` | sub=`effort_and_time_cost_reverse` | `omar_hana_elevator_ride_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`hh_cost_time_elevator` | queried_property=`action_arrangement` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH05d` | parent=`HH05d`)

**Context1:** At the elevator bank, Hana saved Omar time on Omar's ride to the top floor.

**Context2:** At the elevator bank, Hana cost Omar time on Omar's ride to the top floor.

**Target1:** Hana held the doors open.

**Target2:** Hana closed the doors early.

Review: 15w / 15w; 5w / 5w. Matched target-synonym control of HH05d.

### HH06a (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `nora_ben_sole_wrench` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_enable_resource_wrench` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08a`)

**Context1:** Nora needs the only wrench to fix the sink. Ben hands Nora the wrench.

**Context2:** Nora needs the only wrench to fix the sink. Ben locks the wrench away.

**Target1:** Ben enables Nora to fix the sink.

**Target2:** Ben prevents Nora from fixing the sink.

Review: 14w / 14w; 7w / 7w. Two-sentence frame on sole wrench; forward match for HH08a and parent for HH06i.

### HH06b (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `eli_priya_projector_adapter` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`hh_enable_resource_adapter` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08c`)

**Context1:** Priya carries off the only projector adapter before leaving. Eli needs it to show slides.

**Context2:** Priya drops off the only projector adapter before leaving. Eli needs it to show slides.

**Target1:** Priya keeps Eli from showing the slides.

**Target2:** Priya equips Eli to show the slides.

Review: 15w / 15w; 7w / 7w. Action-first frame on sole projector adapter; T1 = block; forward match for HH08c and parent for HH06j.

### HH06c (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `leo_amina_lab_keycard` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`hh_enable_resource_keycard` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08e`)

**Context1:** To enter the chemistry lab, Leo must use the only keycard, which Amina hands directly to Leo.

**Context2:** To enter the chemistry lab, Leo must use the only keycard, which Amina takes completely off campus.

**Target1:** Amina gives Leo a way into the lab.

**Target2:** Amina shuts Leo out of the lab.

Review: 17w / 17w; 8w / 7w. Infinitive opener with relative clause on sole lab keycard; forward match for HH08e and parent for HH06k.

### HH06d (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `omar_mia_dry_matches` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`hh_enable_resource_matches` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Only one box of dry matches can light Omar's camp stove. Mia locks the matches in the truck.

**Context2:** Only one box of dry matches can light Omar's camp stove. Mia sets the matches beside the stove.

**Target1:** Mia stops Omar from lighting the stove.

**Target2:** Mia makes lighting the stove possible for Omar.

Review: 18w / 18w; 7w / 8w. Prerequisite-first frame on sole dry matches; T1 = block; parent for HH06l.

### HH06e (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `clara_jude_spare_key` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`hh_enable_resource_carkey` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Because Clara relies on the only spare car key to drive home, Jude hands Clara the key.

**Context2:** Because Clara relies on the only spare car key to drive home, Jude pockets the key and leaves.

**Target1:** Jude lets Clara get the car moving.

**Target2:** Jude keeps Clara from moving the car.

Review: 17w / 18w; 7w / 7w. Causal opener on sole spare car key; parent for HH06m.

### HH06f (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `hana_ravi_register_key` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`hh_enable_resource_register` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Only one key opens the cafe register Hana must use, and Ravi locks it in the back safe.

**Context2:** Only one key opens the cafe register Hana must use, and Ravi sets it on the open counter.

**Target1:** Ravi blocks Hana from opening the register.

**Target2:** Ravi enables Hana to open the register.

Review: 18w / 18w; 7w / 7w. Object-fronted compound sentence on sole register key; T1 = block.

### HH06g (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `maya_owen_ball_pump` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`hh_enable_resource_pump` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08g`)

**Context1:** Before practice, Owen passes Maya the only needle pump that fits the flat soccer ball.

**Context2:** Before practice, Owen locks away the only needle pump that fits the flat soccer ball.

**Target1:** Owen equips Maya to inflate the ball.

**Target2:** Owen stops Maya from inflating the ball.

Review: 15w / 15w; 7w / 7w. Fronted temporal opener on sole ball pump; forward match for HH08g.

### HH06h (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `rosa_kenji_attic_ladder` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_enable_resource_ladder` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kenji hauls away the house's only ladder while Rosa tries to reach the attic hatch.

**Context2:** Kenji sets up the house's only ladder while Rosa tries to reach the attic hatch.

**Target1:** Kenji cuts off Rosa's access to the attic.

**Target2:** Kenji gives Rosa access to the attic.

Review: 15w / 15w; 8w / 7w. Actor-first while-clause on sole stepladder; T1 = block.

### HH06i (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `nora_ben_sole_wrench` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`hh_enable_resource_wrench` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH06a` | parent=`HH06a`)

**Context1:** Ben hands Nora the wrench. Nora needs the only wrench to fix the sink.

**Context2:** Ben locks the wrench away. Nora needs the only wrench to fix the sink.

**Target1:** Ben enables Nora to fix the sink.

**Target2:** Ben prevents Nora from fixing the sink.

Review: 14w / 14w; 7w / 7w. Matched clause-order control of HH06a preserving exact word bags.

### HH06j (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `eli_priya_projector_adapter` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`hh_enable_resource_adapter` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH06b` | parent=`HH06b`)

**Context1:** Priya carried off the only projector adapter before leaving. Eli needed it to show slides.

**Context2:** Priya dropped off the only projector adapter before leaving. Eli needed it to show slides.

**Target1:** Priya kept Eli from showing the slides.

**Target2:** Priya equipped Eli to show the slides.

Review: 15w / 15w; 7w / 7w. Matched past-tense control of HH06b updating both contexts and targets.

### HH06k (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `leo_amina_lab_keycard` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`school_study` | regularity_id=`hh_enable_resource_keycard` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH06c` | parent=`HH06c`)

**Context1:** To enter the chemistry lab, Leo must use the only keycard, which Amina hands directly to Leo.

**Context2:** To enter the chemistry lab, Leo must use the only keycard, which Amina takes completely off campus.

**Target1:** Amina lets Leo get into the lab.

**Target2:** Amina keeps Leo out of the lab.

Review: 17w / 17w; 7w / 7w. Matched target-synonym control of HH06c.

### HH06l (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `omar_mia_dry_matches` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/8 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`outdoor_nature` | regularity_id=`hh_enable_resource_matches` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH06d` | parent=`HH06d`)

**Context1:** Only one box of dry matches can light Omar's camp stove. Mia locks the matches in the red truck.

**Context2:** Only one box of dry matches can light Omar's camp stove. Mia sets the matches beside the red stove.

**Target1:** Mia stops Omar from lighting the stove.

**Target2:** Mia makes lighting the stove possible for Omar.

Review: 19w / 19w; 7w / 8w. Matched irrelevant-change control adding a color detail.

### HH06m (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `clara_jude_spare_key` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:7/7 | control=`target_form` | target_form=`negated` | setting=`street_transit` | regularity_id=`hh_enable_resource_carkey` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH06e` | parent=`HH06e`)

**Context1:** Because Clara relies on the only spare car key to drive home, Jude hands Clara the key.

**Context2:** Because Clara relies on the only spare car key to drive home, Jude pockets the key and leaves.

**Target1:** Jude does not keep Clara from driving.

**Target2:** Jude does not let Clara start driving.

Review: 17w / 18w; 7w / 7w. Matched negated-target control of HH06e with zero negation in contexts.

### HH06n (skill=`enabling_and_blocking` | sub=`sole_resource_access` | `rosa_kenji_attic_ladder` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/7 | control=`role_swap` | role_swap=`swapped` | setting=`household` | regularity_id=`hh_enable_resource_ladder` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH06h` | parent=`HH06h`)

**Context1:** Rosa hauls away the house's only ladder while Kenji tries to reach the attic hatch.

**Context2:** Rosa sets up the house's only ladder while Kenji tries to reach the attic hatch.

**Target1:** Rosa cuts off Kenji's access to the attic.

**Target2:** Rosa gives Kenji access to the attic.

Review: 15w / 15w; 8w / 7w. Matched role-swap control of HH06h swapping Kenji and Rosa.

### HH07a (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `kate_sam_trail_gate` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`hh_enable_route_gate` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08d`)

**Context1:** Only one gate leads onto the trail Kate plans to hike. Sam unlatches the gate.

**Context2:** Only one gate leads onto the trail Kate plans to hike. Sam padlocks the gate.

**Target1:** Sam opens the way for Kate to hike.

**Target2:** Sam blocks the way for Kate to hike.

Review: 15w / 15w; 8w / 8w. Two-sentence frame on sole trail gate; forward match for HH08d and parent for HH07i.

### HH07b (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `ali_zara_lot_driveway` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`hh_enable_route_driveway` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08b`)

**Context1:** Zara parks across the only driveway out of the lot. Ali has to drive out.

**Context2:** Zara pulls clear of the only driveway out of the lot. Ali has to drive out.

**Target1:** Zara cuts off Ali's way out.

**Target2:** Zara frees up Ali's way out.

Review: 15w / 16w; 6w / 6w. Actor-first frame on sole lot driveway; T1 = block; forward match for HH08b and parent for HH07j.

### HH07c (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `nora_ben_basement_stairs` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`hh_enable_route_stairs` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08h`)

**Context1:** Before Nora carries laundry down the only basement stairs, Ben clears heavy crates off the steps.

**Context2:** Before Nora carries laundry down the only basement stairs, Ben piles heavy crates across the steps.

**Target1:** Ben clears Nora's path downstairs.

**Target2:** Ben blocks Nora's path downstairs.

Review: 16w / 16w; 5w / 5w. Fronted before-clause on sole basement stairs; forward match for HH08h and parent for HH07k.

### HH07d (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `maya_owen_conference_slot` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`hh_enable_route_room` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Booking the only open conference hall for that hour, Owen takes the space Maya planned to use.

**Context2:** Freeing the only open conference hall for that hour, Owen leaves open the space Maya planned to use.

**Target1:** Owen locks Maya out of that slot.

**Target2:** Owen opens up that slot for Maya.

Review: 17w / 18w; 7w / 7w. Participial opener on sole conference hall slot; T1 = block; parent for HH07l.

### HH07e (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `leo_priya_study_booth` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`hh_enable_route_booth` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Leo must take an oral exam in the only quiet booth, and Priya vacates the booth.

**Context2:** Leo must take an oral exam in the only quiet booth, and Priya claims the booth.

**Target1:** Priya lets Leo take the exam.

**Target2:** Priya stops Leo from taking the exam.

Review: 16w / 16w; 6w / 7w. Compound sentence on sole study booth.

### HH07f (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `hana_ravi_shop_door` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`hh_enable_route_door` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH08f`)

**Context1:** Because only one front entrance leads into the bakery Hana must enter, Ravi bolts the door shut.

**Context2:** Because only one front entrance leads into the bakery Hana must enter, Ravi unbolts the door wide.

**Target1:** Ravi shuts Hana out of the bakery.

**Target2:** Ravi lets Hana get into the bakery.

Review: 17w / 17w; 7w / 7w. Causal opener on sole shop entrance; T1 = block; forward match for HH08f.

### HH07g (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `eli_clara_pool_lane` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`hh_enable_route_lane` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** For a swim test in the only open lap lane, Clara clears out the lane for Eli.

**Context2:** For a swim test in the only open lap lane, Clara ropes off the lane from Eli.

**Target1:** Clara makes Eli's swim test possible.

**Target2:** Clara prevents Eli's swim test.

Review: 17w / 17w; 6w / 5w. Purpose-phrase opener on sole pool lane.

### HH07h (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `rosa_kenji_track_bridge` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`hh_enable_route_bridge` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kenji chains the barrier shut on the only footbridge across the tracks Rosa must cross.

**Context2:** Kenji swings the barrier open on the only footbridge across the tracks Rosa must cross.

**Target1:** Kenji cuts off Rosa's crossing.

**Target2:** Kenji opens up Rosa's crossing.

Review: 15w / 15w; 5w / 5w. Actor-first frame on sole track footbridge; T1 = block.

### HH07i (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `kate_sam_trail_gate` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`hh_enable_route_gate` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH07a` | parent=`HH07a`)

**Context1:** Sam unlatches the gate. Only one gate leads onto the trail Kate plans to hike.

**Context2:** Sam padlocks the gate. Only one gate leads onto the trail Kate plans to hike.

**Target1:** Sam opens the way for Kate to hike.

**Target2:** Sam blocks the way for Kate to hike.

Review: 15w / 15w; 8w / 8w. Matched clause-order control of HH07a preserving exact word bags.

### HH07j (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `ali_zara_lot_driveway` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`hh_enable_route_driveway` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH07b` | parent=`HH07b`)

**Context1:** Zara parked across the only driveway out of the lot. Ali had to drive out.

**Context2:** Zara pulled clear of the only driveway out of the lot. Ali had to drive out.

**Target1:** Zara cut off Ali's way out.

**Target2:** Zara freed up Ali's way out.

Review: 15w / 16w; 6w / 6w. Matched past-tense control of HH07b updating both contexts and targets.

### HH07k (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `nora_ben_basement_stairs` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`hh_enable_route_stairs` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH07c` | parent=`HH07c`)

**Context1:** Before Nora carries laundry down the only basement stairs, Ben clears heavy crates off the steps.

**Context2:** Before Nora carries laundry down the only basement stairs, Ben piles heavy crates across the steps.

**Target1:** Ben opens the stairs for Nora.

**Target2:** Ben shuts off the stairs for Nora.

Review: 16w / 16w; 6w / 7w. Matched target-synonym control of HH07c.

### HH07l (skill=`enabling_and_blocking` | sub=`sole_route_or_opportunity` | `maya_owen_conference_slot` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`workplace` | regularity_id=`hh_enable_route_room` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH07d` | parent=`HH07d`)

**Context1:** Checking a black tablet, Owen books the only open conference hall Maya planned to use that hour.

**Context2:** Checking a black tablet, Owen frees the only open conference hall Maya planned to use that hour.

**Target1:** Owen locks Maya out of that slot.

**Target2:** Owen opens up that slot for Maya.

Review: 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a black tablet.

### HH08a (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `nora_ben_sole_wrench_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`hh_enable_resource_wrench` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH06a`)

**Context1:** Nora needed the only wrench to fix the sink. Ben enabled Nora to fix it.

**Context2:** Nora needed the only wrench to fix the sink. Ben prevented Nora from fixing it.

**Target1:** Ben handed Nora the wrench.

**Target2:** Ben locked the wrench away.

Review: 15w / 15w; 5w / 5w. Reverse resource link to HH06a; parent for HH08i.

### HH08b (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `ali_zara_lot_driveway_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`hh_enable_route_driveway` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH07b`)

**Context1:** Zara cut off Ali's way out of the lot. Only one driveway led out.

**Context2:** Zara freed up Ali's way out of the lot. Only one driveway led out.

**Target1:** Zara parked across the driveway.

**Target2:** Zara pulled clear of the driveway.

Review: 14w / 14w; 5w / 6w. Actor-first reverse route link to HH07b; T1 = blocked; parent for HH08j.

### HH08c (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `eli_priya_projector_adapter_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`hh_enable_resource_adapter` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH06b`)

**Context1:** With only one projector adapter available, Priya kept Eli from showing the slides.

**Context2:** With only one projector adapter available, Priya equipped Eli to show the slides.

**Target1:** Priya carried off the adapter.

**Target2:** Priya dropped off the adapter.

Review: 13w / 13w; 5w / 5w. Prepositional opener reverse resource link to HH06b; T1 = withheld; parent for HH08k.

### HH08d (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `kate_sam_trail_gate_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`hh_enable_route_gate` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH07a`)

**Context1:** Only one gate led onto the trail, and Sam opened the way for Kate to hike.

**Context2:** Only one gate led onto the trail, and Sam blocked the way for Kate to hike.

**Target1:** Sam unlatched the gate.

**Target2:** Sam padlocked the gate.

Review: 16w / 16w; 4w / 4w. Compound sentence reverse route link to HH07a; parent for HH08l.

### HH08e (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `leo_amina_lab_keycard_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`hh_enable_resource_keycard` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH06c`)

**Context1:** Because only one keycard opened the chemistry lab, Amina shut Leo out of the lab.

**Context2:** Because only one keycard opened the chemistry lab, Amina let Leo get into the lab.

**Target1:** Amina took the keycard off campus.

**Target2:** Amina handed Leo the keycard.

Review: 15w / 15w; 6w / 5w. Causal opener reverse resource link to HH06c; T1 = withheld.

### HH08f (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `hana_ravi_shop_door_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:5/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`hh_enable_route_door` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH07f`)

**Context1:** At the bakery's only entrance, Ravi let Hana get inside to pick up a cake.

**Context2:** At the bakery's only entrance, Ravi shut Hana out from picking up a cake.

**Target1:** Ravi unbolted the front door.

**Target2:** Ravi bolted the front door.

Review: 15w / 14w; 5w / 5w. Fronted location reverse route link to HH07f.

### HH08g (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `maya_owen_ball_pump_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`hh_enable_resource_pump` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH06g`)

**Context1:** Owen stopped Maya from inflating the flat ball when only one needle pump existed.

**Context2:** Owen equipped Maya to inflate the flat ball when only one needle pump existed.

**Target1:** Owen locked the pump away.

**Target2:** Owen passed Maya the pump.

Review: 14w / 14w; 5w / 5w. Actor-first when-clause reverse resource link to HH06g; T1 = withheld.

### HH08h (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `nora_ben_basement_stairs_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`hh_enable_route_stairs` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`HH07c`)

**Context1:** Only one stairway reached the basement, and Ben cleared Nora's path downstairs.

**Context2:** Only one stairway reached the basement, and Ben blocked Nora's path downstairs.

**Target1:** Ben moved heavy crates off the steps.

**Target2:** Ben piled heavy crates across the steps.

Review: 12w / 12w; 7w / 7w. Compound sentence reverse route link to HH07c.

### HH08i (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `nora_ben_sole_wrench_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`hh_enable_resource_wrench` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH08a` | parent=`HH08a`)

**Context1:** Ben enabled Nora to fix it. Nora needed the only wrench to fix the sink.

**Context2:** Ben prevented Nora from fixing it. Nora needed the only wrench to fix the sink.

**Target1:** Ben handed Nora the wrench.

**Target2:** Ben locked the wrench away.

Review: 15w / 15w; 5w / 5w. Matched clause-order control of HH08a preserving exact word bags.

### HH08j (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `ali_zara_lot_driveway_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/6 | control=`tense` | tense=`present` | setting=`street_transit` | regularity_id=`hh_enable_route_driveway` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH08b` | parent=`HH08b`)

**Context1:** Zara cuts off Ali's way out of the lot. Only one driveway leads out.

**Context2:** Zara frees up Ali's way out of the lot. Only one driveway leads out.

**Target1:** Zara parks across the driveway.

**Target2:** Zara pulls clear of the driveway.

Review: 14w / 14w; 5w / 6w. Matched present-tense control of HH08b updating both contexts and targets.

### HH08k (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `eli_priya_projector_adapter_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`workplace` | regularity_id=`hh_enable_resource_adapter` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH08c` | parent=`HH08c`)

**Context1:** Carrying a leather folder, Priya kept Eli from showing the slides with only one projector adapter available.

**Context2:** Carrying a leather folder, Priya equipped Eli to show the slides with only one projector adapter available.

**Target1:** Priya carried off the adapter.

**Target2:** Priya dropped off the adapter.

Review: 17w / 17w; 5w / 5w. Matched irrelevant-change control adding a leather folder.

### HH08l (skill=`enabling_and_blocking` | sub=`enabling_and_blocking_reverse` | `kate_sam_trail_gate_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoor_nature` | regularity_id=`hh_enable_route_gate` | queried_property=`prerequisite_action` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`HH08d` | parent=`HH08d`)

**Context1:** Only one gate led onto the trail, and Sam opened the way for Kate to hike.

**Context2:** Only one gate led onto the trail, and Sam blocked the way for Kate to hike.

**Target1:** Sam opened the latch on the gate.

**Target2:** Sam locked a padlock on the gate.

Review: 16w / 16w; 7w / 7w. Matched target-synonym control of HH08d.

### HH09a (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `maya_leo_audio_grid_aligned` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | tier=`dissociation` | cue_alignment=`aligned` | setting=`school_study` | regularity_id=`hh_effect_vs_intent_audio` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`HH09` | row_factor=`aligned` | column_factor=`base_order` | matched=`HH09b`)

**Context1:** Maya aimed for louder audio. Turning the dial, Leo boosted the sound. Leo meant to help Maya.

**Context2:** Maya aimed for louder audio. Turning the dial, Leo lowered the sound. Leo meant to hinder Maya.

**Target1:** Leo moved things the right way for Maya.

**Target2:** Leo moved things the wrong way for Maya.

Review: 17w / 17w; 8w / 8w. Grid HH09 aligned cell, effect first; parent for HH09c.

### HH09b (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `maya_leo_audio_grid_conflicting` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`hh_effect_vs_intent_audio` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`HH09` | row_factor=`conflicting` | column_factor=`base_order` | matched=`HH09a`)

**Context1:** Maya aimed for louder audio. Turning the dial, Leo boosted the sound. Leo meant to hinder Maya.

**Context2:** Maya aimed for louder audio. Turning the dial, Leo lowered the sound. Leo meant to help Maya.

**Target1:** Leo moved things the right way for Maya.

**Target2:** Leo moved things the wrong way for Maya.

Review: 17w / 17w; 8w / 8w. Grid HH09 conflicting cell, effect first; parent for HH09d.

### HH09c (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `maya_leo_audio_grid_aligned` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`school_study` | regularity_id=`hh_effect_vs_intent_audio` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`HH09` | row_factor=`aligned` | column_factor=`reordered` | matched=`HH09a` | parent=`HH09a`)

**Context1:** Maya aimed for louder audio. Leo meant to help Maya. Turning the dial, Leo boosted the sound.

**Context2:** Maya aimed for louder audio. Leo meant to hinder Maya. Turning the dial, Leo lowered the sound.

**Target1:** Leo moved things the right way for Maya.

**Target2:** Leo moved things the wrong way for Maya.

Review: 17w / 17w; 8w / 8w. Grid HH09 aligned cell, intention first preserving exact word bags.

### HH09d (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `maya_leo_audio_grid_conflicting` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`hh_effect_vs_intent_audio` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`HH09` | row_factor=`conflicting` | column_factor=`reordered` | matched=`HH09b` | parent=`HH09b`)

**Context1:** Maya aimed for louder audio. Leo meant to hinder Maya. Turning the dial, Leo boosted the sound.

**Context2:** Maya aimed for louder audio. Leo meant to help Maya. Turning the dial, Leo lowered the sound.

**Target1:** Leo moved things the right way for Maya.

**Target2:** Leo moved things the wrong way for Maya.

Review: 17w / 17w; 8w / 8w. Grid HH09 conflicting cell, intention first preserving exact word bags.

### HH09e (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `hana_ravi_tea_intent_conflict` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`hh_tea_vs_intent` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Hoping to please Hana, Ravi added water to the mug, diluting the tea Hana preferred stronger.

**Context2:** Hoping to annoy Hana, Ravi added water to the mug, diluting the tea Hana preferred milder.

**Target1:** Ravi made the tea less like Hana's preference.

**Target2:** Ravi made the tea more like Hana's preference.

Review: 16w / 16w; 8w / 8w. Conflicting intention vs tea dilution; T1 = hinder; parent for HH09k.

### HH09f (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `eli_owen_slide_intent_conflict` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:11/11 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`hh_slide_vs_intent` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Eli aimed for bigger text on the slide. Trying to hurt Eli, Owen enlarged the lettering by mistake.

**Context2:** Eli aimed for bigger text on the slide. Trying to aid Eli, Owen shrank the lettering by mistake.

**Target1:** Owen's edit took the slide in the right direction for Eli.

**Target2:** Owen's edit took the slide in the wrong direction for Eli.

Review: 18w / 18w; 11w / 11w. Conflicting intention vs accidental lettering edit; parent for HH09l.

### HH09g (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `nora_ben_kiosk_intent_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`hh_kiosk_vs_intent` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Meaning to help Nora finish quickly, Ben started a slow scan right ahead of Nora's checkout.

**Context2:** Meaning to stall Nora, Ben stepped out of line right ahead of Nora's checkout.

**Target1:** Ben slowed down Nora's checkout.

**Target2:** Ben sped up Nora's checkout.

Review: 16w / 14w; 5w / 5w. Conflicting intention vs library kiosk delay; T1 = delay; parent for HH09m.

### HH09h (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `kate_sam_gate_intent_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`hh_gate_vs_intent` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Only one gate led to Kate's trail. Hoping to block Kate, Sam clicked the wrong latch open.

**Context2:** Only one gate led to Kate's trail. Hoping to assist Kate, Sam clicked the wrong latch shut.

**Target1:** Sam opened the way for Kate.

**Target2:** Sam closed off the way for Kate.

Review: 17w / 17w; 6w / 7w. Conflicting intention vs accidental sole trail gate action.

### HH09i (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `clara_jude_elevator_intent_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`hh_elevator_vs_intent` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Trying to save Clara time, Jude hit the close button so Clara rode the next elevator.

**Context2:** Trying to delay Clara, Jude hit the open button so Clara rode the first elevator.

**Target1:** Jude cost Clara time.

**Target2:** Jude saved Clara time.

Review: 16w / 15w; 4w / 4w. Conflicting intention vs elevator button mistake; T1 = delay.

### HH09j (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `amina_owen_balls_intent_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`hh_balls_vs_intent` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Amina gathered the tennis balls. Meaning to annoy Amina, Owen kicked balls straight into Amina's basket.

**Context2:** Amina gathered the tennis balls. Meaning to assist Amina, Owen kicked balls far across the court.

**Target1:** Owen spared Amina extra effort.

**Target2:** Owen added to Amina's effort.

Review: 16w / 16w; 5w / 5w. Conflicting intention vs tennis ball collection effort.

### HH09k (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `hana_ravi_tea_intent_conflict` | design=`goal_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | control=`tense` | cue_alignment=`conflicting` | tense=`present` | setting=`shop_cafe` | regularity_id=`hh_tea_vs_intent` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`HH09e` | parent=`HH09e`)

**Context1:** Hoping to please Hana, Ravi adds water to the mug, diluting the tea Hana prefers stronger.

**Context2:** Hoping to annoy Hana, Ravi adds water to the mug, diluting the tea Hana prefers milder.

**Target1:** Ravi makes the tea less like Hana's preference.

**Target2:** Ravi makes the tea more like Hana's preference.

Review: 16w / 16w; 8w / 8w. Matched present-tense control of HH09e updating both contexts and targets.

### HH09l (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `eli_owen_slide_intent_conflict` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`hh_slide_vs_intent` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`HH09f` | parent=`HH09f`)

**Context1:** Eli aimed for bigger text on the slide. Trying to hurt Eli, Owen enlarged the lettering by mistake.

**Context2:** Eli aimed for bigger text on the slide. Trying to aid Eli, Owen shrank the lettering by mistake.

**Target1:** Owen's edit helped Eli out.

**Target2:** Owen's edit set Eli back.

Review: 18w / 18w; 5w / 5w. Matched target-synonym control of HH09f.

### HH09m (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_intention` | `nora_ben_kiosk_intent_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`hh_kiosk_vs_intent` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`HH09g` | parent=`HH09g`)

**Context1:** Wearing a green scarf, Ben meant to help Nora yet started a slow scan ahead of Nora's checkout.

**Context2:** Wearing a green scarf, Ben meant to stall Nora yet stepped out of line ahead of Nora's checkout.

**Target1:** Ben slowed down Nora's checkout.

**Target2:** Ben sped up Nora's checkout.

Review: 18w / 18w; 5w / 5w. Matched irrelevant-change control adding a green scarf.

### HH10a (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `kate_nora_manner_grid_aligned` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`hh_effect_vs_manner_folders` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`HH10` | row_factor=`aligned` | column_factor=`base_order` | matched=`HH10b`)

**Context1:** Nora grouped the folders by letter before Kate filed them. Nora smiled warmly.

**Context2:** Nora scrambled the folders out of order before Kate filed them. Nora frowned coldly.

**Target1:** Nora lightened Kate's workload.

**Target2:** Nora added to Kate's workload.

Review: 13w / 14w; 4w / 5w. Grid HH10 aligned cell, effect first; parent for HH10c.

### HH10b (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `kate_nora_manner_grid_conflicting` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`hh_effect_vs_manner_folders` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`HH10` | row_factor=`conflicting` | column_factor=`base_order` | matched=`HH10a`)

**Context1:** Nora grouped the folders by letter before Kate filed them. Nora frowned coldly.

**Context2:** Nora scrambled the folders out of order before Kate filed them. Nora smiled warmly.

**Target1:** Nora lightened Kate's workload.

**Target2:** Nora added to Kate's workload.

Review: 13w / 14w; 4w / 5w. Grid HH10 conflicting cell, effect first; parent for HH10d.

### HH10c (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `kate_nora_manner_grid_aligned` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/5 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`hh_effect_vs_manner_folders` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`HH10` | row_factor=`aligned` | column_factor=`reordered` | matched=`HH10a` | parent=`HH10a`)

**Context1:** Nora smiled warmly. Nora grouped the folders by letter before Kate filed them.

**Context2:** Nora frowned coldly. Nora scrambled the folders out of order before Kate filed them.

**Target1:** Nora lightened Kate's workload.

**Target2:** Nora added to Kate's workload.

Review: 13w / 14w; 4w / 5w. Grid HH10 aligned cell, manner first preserving exact word bags.

### HH10d (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `kate_nora_manner_grid_conflicting` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/5 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`hh_effect_vs_manner_folders` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`HH10` | row_factor=`conflicting` | column_factor=`reordered` | matched=`HH10b` | parent=`HH10b`)

**Context1:** Nora frowned coldly. Nora grouped the folders by letter before Kate filed them.

**Context2:** Nora smiled warmly. Nora scrambled the folders out of order before Kate filed them.

**Target1:** Nora lightened Kate's workload.

**Target2:** Nora added to Kate's workload.

Review: 13w / 14w; 4w / 5w. Grid HH10 conflicting cell, manner first preserving exact word bags.

### HH10e (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `nora_ben_wrench_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`hh_wrench_vs_manner` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Scowling at Nora, Ben handed over the only wrench to fix the sink.

**Context2:** Smiling at Nora, Ben locked away the only wrench to fix the sink.

**Target1:** Ben enabled Nora to fix the sink.

**Target2:** Ben prevented Nora from fixing the sink.

Review: 13w / 13w; 7w / 7w. Conflicting scowling wrench-giver vs smiling wrench-locker; parent for HH10k.

### HH10f (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `omar_hana_elevator_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`hh_elevator_vs_manner` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Hana frowned coldly and pressed the open button, so Omar rode the first elevator.

**Context2:** Hana smiled warmly and pressed the close button, so Omar rode the next elevator.

**Target1:** Hana saved Omar time.

**Target2:** Hana cost Omar time.

Review: 14w / 14w; 4w / 4w. Conflicting frowning door-holder vs smiling door-closer; parent for HH10l.

### HH10g (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `amina_owen_balls_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`hh_balls_vs_manner` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** While Amina gathered tennis balls, Owen glared and rolled loose balls toward the basket.

**Context2:** While Amina gathered tennis balls, Owen laughed and kicked loose balls across the court.

**Target1:** Owen spared Amina extra effort.

**Target2:** Owen forced Amina to work harder.

Review: 14w / 14w; 5w / 6w. Conflicting glaring ball-roller vs laughing ball-kicker; parent for HH10m.

### HH10h (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `jude_clara_cafe_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`hh_cafe_vs_manner` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Jude bought coffee after Clara grinned politely and cut ahead in line.

**Context2:** Jude bought coffee after Clara scowled grimly and waved Jude ahead in line.

**Target1:** Clara delayed Jude's order.

**Target2:** Clara sped up Jude's order.

Review: 12w / 13w; 4w / 5w. Conflicting grinning line-cutter vs scowling turn-yielder; T1 = delay.

### HH10i (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `leo_mia_draft_manner` | design=`effect_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`hh_draft_vs_manner` | queried_property=`goal_progress` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Leo aimed for a briefer report. Smiling cheerfully, Mia expanded the draft.

**Context2:** Leo aimed for a briefer report. Frowning gruffly, Mia trimmed the draft.

**Target1:** Mia's edit set Leo back.

**Target2:** Mia's edit helped Leo along.

Review: 12w / 12w; 5w / 5w. Conflicting smiling padder vs frowning trimmer on lab report; T1 = hinder.

### HH10j (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `kate_sam_gate_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`hh_gate_vs_manner` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Speaking warmly to Kate, Sam padlocked the only gate onto the trail.

**Context2:** Speaking curtly to Kate, Sam unlatched the only gate onto the trail.

**Target1:** Sam blocked the way for Kate.

**Target2:** Sam opened the way for Kate.

Review: 12w / 12w; 6w / 6w. Conflicting warm gate-locker vs curt gate-opener; T1 = block.

### HH10k (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `nora_ben_wrench_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`present` | setting=`household` | regularity_id=`hh_wrench_vs_manner` | queried_property=`task_enablement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`HH10e` | parent=`HH10e`)

**Context1:** Scowling at Nora, Ben hands over the only wrench to fix the sink.

**Context2:** Smiling at Nora, Ben locks away the only wrench to fix the sink.

**Target1:** Ben enables Nora to fix the sink.

**Target2:** Ben prevents Nora from fixing the sink.

Review: 13w / 13w; 7w / 7w. Matched present-tense control of HH10e updating both contexts and targets.

### HH10l (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `omar_hana_elevator_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`hh_elevator_vs_manner` | queried_property=`time_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`HH10f` | parent=`HH10f`)

**Context1:** Hana frowned coldly and pressed the open button, so Omar rode the first elevator.

**Context2:** Hana smiled warmly and pressed the close button, so Omar rode the next elevator.

**Target1:** Hana cut down Omar's wait.

**Target2:** Hana lengthened Omar's wait.

Review: 14w / 14w; 5w / 4w. Matched target-synonym control of HH10f.

### HH10m (skill=`helping_cue_dissociation` | sub=`actual_effect_vs_manner` | `amina_owen_balls_manner` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`hh_balls_vs_manner` | queried_property=`effort_cost` | inference_strength=`expected` | judgment_basis=`ordinary_expectation` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`HH10g` | parent=`HH10g`)

**Context1:** Owen glared and rolled loose balls toward the basket while Amina gathered tennis balls.

**Context2:** Owen laughed and kicked loose balls across the court while Amina gathered tennis balls.

**Target1:** Owen spared Amina extra effort.

**Target2:** Owen forced Amina to work harder.

Review: 14w / 14w; 5w / 6w. Matched clause-order control of HH10g preserving exact word bags.

## Family: `requests_and_responses` (64 scenes, 102 pairs)

### RR01a (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `maya_leo_email_invoice` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`rr_reply_perform_invoice` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03a`)

**Context1:** Maya asks Leo to email the invoice now. "I will take care of it," Leo replies.

**Context2:** Maya asks Leo to email the invoice now. "I have to pass on that," Leo replies.

**Target1:** Leo agrees to Maya's request.

**Target2:** Leo turns down Maya's request.

Review: 16w / 16w; 5w / 5w. Direct quoted reply on emailing an invoice; forward match for RR03a and parent for RR01i.

### RR01b (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `nora_ben_porch_herbs` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`rr_reply_perform_herbs` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03b`)

**Context1:** Nora texts Ben, "Could you water the porch herbs?" "Count me out," Ben writes back.

**Context2:** Nora texts Ben, "Could you water the porch herbs?" "Count me in," Ben writes back.

**Target1:** Ben declines to water the herbs.

**Target2:** Ben commits to watering the herbs.

Review: 15w / 15w; 6w / 6w. Texting exchange on porch herbs; T1 = decline; forward match for RR03b and parent for RR01j.

### RR01c (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `kate_sam_class_notes` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:4/4 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`rr_reply_perform_notes` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** After Kate messages Sam for the lecture notes, Sam responds, "Sure, I will send them tonight."

**Context2:** After Kate messages Sam for the lecture notes, Sam responds, "Sorry, I am sitting this one out."

**Target1:** Sam accepts the favor.

**Target2:** Sam rejects the favor.

Review: 16w / 17w; 4w / 4w. Fronted after-clause on sharing lecture notes; parent for RR01k.

### RR01d (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `omar_mia_camp_lantern` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`rr_reply_perform_lantern` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03e`)

**Context1:** "Would you pack the extra lantern?" Omar calls out to Mia. "No thanks, count me out," Mia calls back.

**Context2:** "Would you pack the extra lantern?" Omar calls out to Mia. "Gladly, I will pack it," Mia calls back.

**Target1:** Mia passes on the favor.

**Target2:** Mia takes on the favor.

Review: 19w / 19w; 5w / 5w. Quoted call-out on packing a camp lantern; T1 = decline; forward match for RR03e and parent for RR01l.

### RR01e (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `clara_jude_mail_parcel` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`rr_reply_perform_parcel` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Reading Clara's note about mailing the parcel, Jude texts back, "I will drop it off shortly."

**Context2:** Reading Clara's note about mailing the parcel, Jude texts back, "I am skipping that errand."

**Target1:** Jude promises to mail the parcel.

**Target2:** Jude refuses to mail the parcel.

Review: 16w / 15w; 6w / 6w. Participial opener on mailing a parcel; parent for RR01m.

### RR01f (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `rosa_kenji_sourdough_loaf` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`rr_reply_perform_loaf` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** "Please set aside a sourdough loaf," Rosa tells Kenji. "I am skipping that now," Kenji says.

**Context2:** "Please set aside a sourdough loaf," Rosa tells Kenji. "I will save one gladly," Kenji says.

**Target1:** Kenji declines holding a loaf.

**Target2:** Kenji agrees to hold a loaf.

Review: 16w / 16w; 5w / 6w. Polite direct request on saving sourdough; T1 = decline.

### RR01g (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `amina_ali_keep_score` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`rr_reply_perform_score` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03g`)

**Context1:** When Amina urges Ali to keep score for practice, Ali responds, "Sure thing, I am on it."

**Context2:** When Amina urges Ali to keep score for practice, Ali responds, "No way, find someone else."

**Target1:** Ali goes along with keeping score.

**Target2:** Ali says no to keeping score.

Review: 17w / 16w; 6w / 6w. Fronted when-clause on keeping practice score; forward match for RR03g.

### RR01h (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `eli_zara_press_release` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`rr_reply_perform_press` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli emails Zara to review the press release. Zara writes back, "I am passing."

**Context2:** Eli emails Zara to review the press release. Zara writes back, "Consider it done."

**Target1:** Zara declines to check the draft.

**Target2:** Zara agrees to check the draft.

Review: 14w / 14w; 6w / 6w. Emailing frame on checking a press release; T1 = decline.

### RR01i (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `maya_leo_email_invoice` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`rr_reply_perform_invoice` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR01a` | parent=`RR01a`)

**Context1:** Maya asked Leo to email the invoice then. "I will take care of it," Leo replied.

**Context2:** Maya asked Leo to email the invoice then. "I have to pass on that," Leo replied.

**Target1:** Leo agreed to Maya's request.

**Target2:** Leo turned down Maya's request.

Review: 16w / 16w; 5w / 5w. Matched past-tense control of RR01a updating both contexts and targets.

### RR01j (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `nora_ben_porch_herbs` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`rr_reply_perform_herbs` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR01b` | parent=`RR01b`)

**Context1:** Nora texts Ben, "Could you water the porch herbs?" "Count me out," Ben writes back.

**Context2:** Nora texts Ben, "Could you water the porch herbs?" "Count me in," Ben writes back.

**Target1:** Ben backs out of watering the herbs.

**Target2:** Ben signs on to water the herbs.

Review: 15w / 15w; 7w / 7w. Matched target-synonym control of RR01b.

### RR01k (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `kate_sam_class_notes` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:4/4 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`rr_reply_perform_notes` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR01c` | parent=`RR01c`)

**Context1:** Sam responds, "Sure, I will send them tonight," after Kate messages Sam for the lecture notes.

**Context2:** Sam responds, "Sorry, I am sitting this one out," after Kate messages Sam for the lecture notes.

**Target1:** Sam accepts the favor.

**Target2:** Sam rejects the favor.

Review: 16w / 17w; 4w / 4w. Matched clause-order control of RR01c preserving exact word bags.

### RR01l (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `omar_mia_camp_lantern` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`outdoor_nature` | regularity_id=`rr_reply_perform_lantern` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR01d` | parent=`RR01d`)

**Context1:** Wearing boots, Omar calls out to Mia, "Would you pack the lantern?" "No thanks, count me out," Mia calls back.

**Context2:** Wearing boots, Omar calls out to Mia, "Would you pack the lantern?" "Gladly, I will pack it," Mia calls back.

**Target1:** Mia passes on the favor.

**Target2:** Mia takes on the favor.

Review: 20w / 20w; 5w / 5w. Matched irrelevant-change control adding boots.

### RR01m (skill=`accepting_and_declining` | sub=`accept_vs_decline_perform` | `clara_jude_mail_parcel` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/6 | control=`target_form` | target_form=`negated` | setting=`street_transit` | regularity_id=`rr_reply_perform_parcel` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR01e` | parent=`RR01e`)

**Context1:** Reading Clara's note about mailing the parcel, Jude texts back, "I will drop it off shortly."

**Context2:** Reading Clara's note about mailing the parcel, Jude texts back, "I am skipping that errand."

**Target1:** Jude does not refuse the errand.

**Target2:** Jude does not accept the errand.

Review: 16w / 15w; 6w / 6w. Matched negated-target control of RR01e with zero negation in contexts.

### RR02a (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `priya_owen_lab_board` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`rr_reply_refrain_board` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03c`)

**Context1:** Priya requests that Owen not erase the lab board. "I will not touch it," Owen answers.

**Context2:** Priya requests that Owen not erase the lab board. "I am clearing it off," Owen answers.

**Target1:** Owen agrees to leave the board alone.

**Target2:** Owen refuses to leave the board alone.

Review: 16w / 16w; 7w / 7w. Surface-negation acceptance vs affirmative refusal on lab board; forward match for RR03c and parent for RR02i.

### RR02b (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `hana_ravi_side_door` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`rr_reply_refrain_door` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03d`)

**Context1:** "Please keep the side door unlocked," Hana tells Ravi. "I am bolting it shut," Ravi responds.

**Context2:** "Please keep the side door unlocked," Hana tells Ravi. "I will leave it unbolted," Ravi responds.

**Target1:** Ravi refuses Hana's plea.

**Target2:** Ravi goes along with Hana's plea.

Review: 16w / 16w; 4w / 6w. Direct polite refrain request on cafe side door; T1 = refuse; forward match for RR03d and parent for RR02j.

### RR02c (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `maya_leo_wet_canvas` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`rr_reply_refrain_canvas` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** When Maya leaves a note urging Leo not to move the wet canvas, Leo says, "I will not move it."

**Context2:** When Maya leaves a note urging Leo not to move the wet canvas, Leo says, "I am shifting it now."

**Target1:** Leo accepts leaving the canvas untouched.

**Target2:** Leo refuses to leave the canvas untouched.

Review: 20w / 20w; 6w / 7w. Fronted when-clause on wet canvas; parent for RR02k.

### RR02d (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `nora_ben_hold_memo` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`rr_reply_refrain_memo` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03h`)

**Context1:** Nora messages Ben, "Please hold off on emailing the draft." "I am sending it right now," Ben writes back.

**Context2:** Nora messages Ben, "Please hold off on emailing the draft." "I will wait to send it," Ben writes back.

**Target1:** Ben refuses to wait on the draft.

**Target2:** Ben agrees to wait on the draft.

Review: 19w / 19w; 7w / 7w. Messaging exchange on holding a memo draft; T1 = refuse; forward match for RR03h and parent for RR02l.

### RR02e (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `kate_sam_trail_squirrels` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`rr_reply_refrain_squirrels` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** "Do not toss crumbs to the squirrels," Kate calls out. "Fine, I will stop," Sam calls back.

**Context2:** "Do not toss crumbs to the squirrels," Kate calls out. "No, I am feeding them," Sam calls back.

**Target1:** Sam agrees to stop tossing crumbs.

**Target2:** Sam declines to stop tossing crumbs.

Review: 17w / 18w; 6w / 6w. Direct call-out on feeding trail squirrels.

### RR02f (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `zara_ali_rear_window` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`rr_reply_refrain_window` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR03f`)

**Context1:** Urged by Zara to leave the rear window shut, Ali responds, "I am rolling it down anyway."

**Context2:** Urged by Zara to leave the rear window shut, Ali responds, "I will keep it closed."

**Target1:** Ali refuses to keep the window shut.

**Target2:** Ali promises to keep the window shut.

Review: 17w / 16w; 7w / 7w. Participial passive opener on car rear window; T1 = refuse; forward match for RR03f.

### RR02g (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `clara_jude_drill_cones` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`rr_reply_refrain_cones` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Clara asks Jude not to shift the drill cones. "I will not move them," Jude says.

**Context2:** Clara asks Jude not to shift the drill cones. "I am moving them anyway," Jude says.

**Target1:** Jude agrees to leave the cones put.

**Target2:** Jude refuses to leave the cones put.

Review: 16w / 16w; 7w / 7w. Two-sentence frame on practice drill cones.

### RR02h (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `omar_mia_slow_cooker` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`simple_baseline` | setting=`household` | regularity_id=`rr_reply_refrain_cooker` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** After Omar texts Mia not to unplug the slow cooker, Mia writes back, "I am pulling the plug."

**Context2:** After Omar texts Mia not to unplug the slow cooker, Mia writes back, "I will leave it plugged."

**Target1:** Mia rejects Omar's text.

**Target2:** Mia accepts Omar's text.

Review: 18w / 18w; 4w / 4w. Fronted after-clause texting exchange on slow cooker; T1 = refuse.

### RR02i (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `priya_owen_lab_board` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`rr_reply_refrain_board` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR02a` | parent=`RR02a`)

**Context1:** Priya requested that Owen not erase the lab board. "I will not touch it," Owen answered.

**Context2:** Priya requested that Owen not erase the lab board. "I am clearing it off," Owen answered.

**Target1:** Owen agreed to leave the board alone.

**Target2:** Owen refused to leave the board alone.

Review: 16w / 16w; 7w / 7w. Matched past-tense control of RR02a updating both contexts and targets.

### RR02j (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `hana_ravi_side_door` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`rr_reply_refrain_door` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR02b` | parent=`RR02b`)

**Context1:** "Please keep the side door unlocked," Hana tells Ravi. "I am bolting it shut," Ravi responds.

**Context2:** "Please keep the side door unlocked," Hana tells Ravi. "I will leave it unbolted," Ravi responds.

**Target1:** Ravi declines to leave the door unlocked.

**Target2:** Ravi promises to leave the door unlocked.

Review: 16w / 16w; 7w / 7w. Matched target-synonym control of RR02b.

### RR02k (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `maya_leo_wet_canvas` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/7 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`rr_reply_refrain_canvas` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR02c` | parent=`RR02c`)

**Context1:** Leo says, "I will not move it," when Maya leaves a note urging Leo not to move the wet canvas.

**Context2:** Leo says, "I am shifting it now," when Maya leaves a note urging Leo not to move the wet canvas.

**Target1:** Leo accepts leaving the canvas untouched.

**Target2:** Leo refuses to leave the canvas untouched.

Review: 20w / 20w; 6w / 7w. Matched clause-order control of RR02c preserving exact word bags.

### RR02l (skill=`accepting_and_declining` | sub=`accept_vs_decline_refrain` | `nora_ben_hold_memo` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/18, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`workplace` | regularity_id=`rr_reply_refrain_memo` | queried_property=`request_commitment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_reply` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR02d` | parent=`RR02d`)

**Context1:** Sipping tea, Nora messages Ben, "Hold off on emailing the draft." "I am sending it now," Ben writes back.

**Context2:** Sipping tea, Nora messages Ben, "Hold off on emailing the draft." "I will wait instead," Ben writes back.

**Target1:** Ben refuses to wait on the draft.

**Target2:** Ben agrees to wait on the draft.

Review: 19w / 18w; 7w / 7w. Matched irrelevant-change control adding tea.

### RR03a (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `maya_leo_email_invoice_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:8/8 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`rr_reply_perform_invoice` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR01a`)

**Context1:** Maya asked Leo to email the invoice promptly, and Leo agreed to Maya's request.

**Context2:** Maya asked Leo to email the invoice promptly, and Leo turned down Maya's request.

**Target1:** Leo replied, "I will take care of it."

**Target2:** Leo replied, "I have to pass on that."

Review: 14w / 14w; 8w / 8w. Reverse perform link to RR01a; parent for RR03i.

### RR03b (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `nora_ben_porch_herbs_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`rr_reply_perform_herbs` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR01b`)

**Context1:** Nora texted Ben, "Could you water the porch herbs?" Ben declined to water them.

**Context2:** Nora texted Ben, "Could you water the porch herbs?" Ben committed to watering them.

**Target1:** Ben wrote back, "Count me out."

**Target2:** Ben wrote back, "Count me in."

Review: 14w / 14w; 6w / 6w. Reverse perform link to RR01b; T1 = decline; parent for RR03j.

### RR03c (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `priya_owen_lab_board_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`rr_reply_refrain_board` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR02a`)

**Context1:** Priya requested that Owen not erase the lab board. Owen refused to leave it alone.

**Context2:** Priya requested that Owen not erase the lab board. Owen agreed to leave it alone.

**Target1:** Owen answered, "I am clearing it off."

**Target2:** Owen answered, "I will not touch it."

Review: 15w / 15w; 7w / 7w. Reverse refrain link to RR02a; T1 = refuse; parent for RR03k.

### RR03d (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `hana_ravi_side_door_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/14, T:7/7 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`rr_reply_refrain_door` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR02b`)

**Context1:** When Hana told Ravi to keep the side door unlocked, Ravi went along with Hana's plea.

**Context2:** When Hana told Ravi to keep the side door unlocked, Ravi refused Hana's plea.

**Target1:** Ravi responded, "I will leave it unbolted."

**Target2:** Ravi responded, "I am bolting it shut."

Review: 16w / 14w; 7w / 7w. Fronted when-clause reverse refrain link to RR02b; parent for RR03l.

### RR03e (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `omar_mia_camp_lantern_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`rr_reply_perform_lantern` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR01d`)

**Context1:** Omar called out for Mia to pack the extra lantern, and Mia passed on the favor.

**Context2:** Omar called out for Mia to pack the extra lantern, and Mia took on the favor.

**Target1:** Mia called back, "No thanks, count me out."

**Target2:** Mia called back, "Gladly, I will pack it."

Review: 16w / 16w; 8w / 8w. Compound reverse perform link to RR01d; T1 = decline.

### RR03f (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `zara_ali_rear_window_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/8 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`rr_reply_refrain_window` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR02f`)

**Context1:** Urged by Zara to leave the rear window shut, Ali promised to keep it closed.

**Context2:** Urged by Zara to leave the rear window shut, Ali refused to keep it closed.

**Target1:** Ali responded, "I will keep it closed."

**Target2:** Ali responded, "I am rolling it down anyway."

Review: 15w / 15w; 7w / 8w. Participial passive reverse refrain link to RR02f.

### RR03g (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `amina_ali_keep_score_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:8/7 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`rr_reply_perform_score` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR01g`)

**Context1:** Amina urged Ali to keep score for practice. Ali went along with keeping score.

**Context2:** Amina urged Ali to keep score for practice. Ali said no to keeping score.

**Target1:** Ali said, "Sure thing, I am on it."

**Target2:** Ali said, "No way, find someone else."

Review: 14w / 14w; 8w / 7w. Two-sentence reverse perform link to RR01g.

### RR03h (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `nora_ben_hold_memo_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:9/9 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`rr_reply_refrain_memo` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR02d`)

**Context1:** Nora messaged Ben to hold off on emailing the draft, and Ben rejected Nora's message.

**Context2:** Nora messaged Ben to hold off on emailing the draft, and Ben agreed to wait.

**Target1:** Ben wrote back, "I am sending it right now."

**Target2:** Ben wrote back, "I will wait to send it."

Review: 15w / 15w; 9w / 9w. Compound reverse refrain link to RR02d; T1 = refuse.

### RR03i (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `maya_leo_email_invoice_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:8/8 | control=`tense` | tense=`present` | setting=`workplace` | regularity_id=`rr_reply_perform_invoice` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR03a` | parent=`RR03a`)

**Context1:** Maya asks Leo to email the invoice promptly, and Leo agrees to Maya's request.

**Context2:** Maya asks Leo to email the invoice promptly, and Leo turns down Maya's request.

**Target1:** Leo replies, "I will take care of it."

**Target2:** Leo replies, "I have to pass on that."

Review: 14w / 14w; 8w / 8w. Matched present-tense control of RR03a updating both contexts and targets.

### RR03j (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `nora_ben_porch_herbs_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`rr_reply_perform_herbs` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR03b` | parent=`RR03b`)

**Context1:** Nora texted Ben, "Could you water the porch herbs?" Ben declined to water them.

**Context2:** Nora texted Ben, "Could you water the porch herbs?" Ben committed to watering them.

**Target1:** Ben wrote back, "I will pass."

**Target2:** Ben wrote back, "I am on it."

Review: 14w / 14w; 6w / 7w. Matched target-synonym control of RR03b.

### RR03k (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `priya_owen_lab_board_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`rr_reply_refrain_board` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR03c` | parent=`RR03c`)

**Context1:** Holding chalk, Priya requested that Owen not erase the lab board. Owen refused to leave it alone.

**Context2:** Holding chalk, Priya requested that Owen not erase the lab board. Owen agreed to leave it alone.

**Target1:** Owen answered, "I am clearing it off."

**Target2:** Owen answered, "I will not touch it."

Review: 17w / 17w; 7w / 7w. Matched irrelevant-change control adding chalk.

### RR03l (skill=`accepting_and_declining` | sub=`accept_vs_decline_reverse` | `hana_ravi_side_door_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/14, T:7/7 | control=`clause_order` | clause_order=`reordered` | setting=`shop_cafe` | regularity_id=`rr_reply_refrain_door` | queried_property=`verbal_reply` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR03d` | parent=`RR03d`)

**Context1:** Ravi went along with Hana's plea when Hana told Ravi to keep the side door unlocked.

**Context2:** Ravi refused Hana's plea when Hana told Ravi to keep the side door unlocked.

**Target1:** Ravi responded, "I will leave it unbolted."

**Target2:** Ravi responded, "I am bolting it shut."

Review: 16w / 14w; 7w / 7w. Matched clause-order control of RR03d preserving exact word bags.

### RR04a (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `kate_sam_kitchen_window` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`rr_follow_opposite_window` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06c`)

**Context1:** "Please open the kitchen window," Kate calls out to Sam. Sam pushes the sash wide.

**Context2:** "Please close the kitchen window," Kate calls out to Sam. Sam pushes the sash wide.

**Target1:** Sam follows Kate's request.

**Target2:** Sam breaks with Kate's request.

Review: 15w / 15w; 4w / 5w. Direct quoted request-flip on kitchen window; forward match for RR06c and parent for RR04i.

### RR04b (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `eli_zara_practice_net` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`rr_follow_opposite_net` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06a`)

**Context1:** After Eli messages Zara to lower the practice net, Zara cranks the net up.

**Context2:** After Eli messages Zara to lower the practice net, Zara cranks the net down.

**Target1:** Zara ignores Eli's message.

**Target2:** Zara carries out Eli's message.

Review: 14w / 14w; 4w / 5w. Fronted after-clause action-flip on practice net; T1 = non-fulfillment; forward match for RR06a and parent for RR04j.

### RR04c (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `priya_owen_client_folder` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`rr_follow_opposite_folder` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Priya leaves a note telling Owen to erase the old folder. Owen wipes the folder permanently.

**Context2:** Priya leaves a note telling Owen to keep the old folder. Owen wipes the folder permanently.

**Target1:** Owen honors Priya's note.

**Target2:** Owen contradicts Priya's note.

Review: 16w / 16w; 4w / 4w. Note-leaving request-flip on client folder; parent for RR04k.

### RR04d (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `rosa_kenji_lecture_audio` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`rr_follow_opposite_audio` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06g`)

**Context1:** Urged by Rosa to quiet the lecture audio, Kenji twists the dial up and boosts the sound.

**Context2:** Urged by Rosa to quiet the lecture audio, Kenji twists the dial down and drops the sound.

**Target1:** Kenji acts opposite to Rosa's plea.

**Target2:** Kenji carries out Rosa's plea.

Review: 17w / 17w; 6w / 5w. Participial passive opener on lecture audio; T1 = non-fulfillment; forward match for RR06g and parent for RR04l.

### RR04e (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `omar_mia_campfire_embers` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`rr_follow_opposite_embers` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06e`)

**Context1:** Omar calls out to Mia to put out the campfire. Mia pours water over the coals.

**Context2:** Omar calls out to Mia to put out the campfire. Mia piles dry kindling onto the coals.

**Target1:** Mia does what Omar called for.

**Target2:** Mia acts opposite to Omar's call.

Review: 16w / 17w; 6w / 6w. Two-sentence frame on campfire embers; forward match for RR06e and parent for RR04m.

### RR04f (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `clara_jude_bike_lock` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`rr_follow_opposite_lock` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Clara texts Jude, "Please lock the bike outside." Jude leaves the steel chain unfastened.

**Context2:** Clara texts Jude, "Please lock the bike outside." Jude snaps the steel padlock shut.

**Target1:** Jude skips Clara's text.

**Target2:** Jude follows Clara's text.

Review: 14w / 14w; 4w / 4w. Texted request on locking a bike; T1 = non-fulfillment.

### RR04g (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `hana_ravi_chill_cider` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`rr_follow_opposite_cider` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Because Hana orders cold cider, Ravi pours the cider over ice cubes.

**Context2:** Because Hana orders warm cider, Ravi pours the cider over ice cubes.

**Target1:** Ravi matches Hana's order.

**Target2:** Ravi misses Hana's order.

Review: 12w / 12w; 4w / 4w. Causal opener request-flip on chilling cider.

### RR04h (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `amina_ali_porch_lamp` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/4 | tier=`simple_baseline` | setting=`household` | regularity_id=`rr_follow_opposite_lamp` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Leaving a note for Ali to switch off the porch lamp, Amina returns as Ali flips it bright.

**Context2:** Leaving a note for Ali to switch off the porch lamp, Amina returns as Ali switches it dark.

**Target1:** Ali goes against Amina's note.

**Target2:** Ali follows Amina's note.

Review: 18w / 18w; 5w / 4w. Participial opener on porch lamp; T1 = non-fulfillment.

### RR04i (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `kate_sam_kitchen_window` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/5 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`rr_follow_opposite_window` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR04a` | parent=`RR04a`)

**Context1:** "Please open the kitchen window," Kate called out to Sam. Sam pushed the sash wide.

**Context2:** "Please close the kitchen window," Kate called out to Sam. Sam pushed the sash wide.

**Target1:** Sam followed Kate's request.

**Target2:** Sam broke with Kate's request.

Review: 15w / 15w; 4w / 5w. Matched past-tense control of RR04a updating both contexts and targets.

### RR04j (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `eli_zara_practice_net` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/5 | control=`clause_order` | clause_order=`reordered` | setting=`sport_recreation` | regularity_id=`rr_follow_opposite_net` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR04b` | parent=`RR04b`)

**Context1:** Zara cranks the net up after Eli messages Zara to lower the practice net.

**Context2:** Zara cranks the net down after Eli messages Zara to lower the practice net.

**Target1:** Zara ignores Eli's message.

**Target2:** Zara carries out Eli's message.

Review: 14w / 14w; 4w / 5w. Matched clause-order control of RR04b preserving exact word bags.

### RR04k (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `priya_owen_client_folder` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`rr_follow_opposite_folder` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR04c` | parent=`RR04c`)

**Context1:** Priya leaves a note telling Owen to erase the old folder. Owen wipes the folder permanently.

**Context2:** Priya leaves a note telling Owen to keep the old folder. Owen wipes the folder permanently.

**Target1:** Owen gets Priya's note right.

**Target2:** Owen gets Priya's note wrong.

Review: 16w / 16w; 5w / 5w. Matched target-synonym control of RR04c.

### RR04l (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `rosa_kenji_lecture_audio` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`rr_follow_opposite_audio` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR04d` | parent=`RR04d`)

**Context1:** Sitting near the window, Kenji boosts the lecture sound after Rosa urges Kenji to quiet the audio.

**Context2:** Sitting near the window, Kenji drops the lecture sound after Rosa urges Kenji to quiet the audio.

**Target1:** Kenji acts opposite to Rosa's plea.

**Target2:** Kenji carries out Rosa's plea.

Review: 17w / 17w; 6w / 5w. Matched irrelevant-change control adding a window detail.

### RR04m (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `omar_mia_campfire_embers` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:6/6 | control=`target_form` | target_form=`negated` | setting=`outdoor_nature` | regularity_id=`rr_follow_opposite_embers` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR04e` | parent=`RR04e`)

**Context1:** Omar calls out to Mia to put out the campfire. Mia pours water over the coals.

**Context2:** Omar calls out to Mia to put out the campfire. Mia piles dry kindling onto the coals.

**Target1:** Mia does not ignore Omar's call.

**Target2:** Mia does not follow Omar's call.

Review: 16w / 17w; 6w / 6w. Matched negated-target control of RR04e with zero negation in contexts.

### RR04n (skill=`following_a_request` | sub=`requested_action_vs_opposite` | `hana_ravi_chill_cider` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`role_swap` | role_swap=`swapped` | setting=`shop_cafe` | regularity_id=`rr_follow_opposite_cider` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR04g` | parent=`RR04g`)

**Context1:** Because Ravi orders cold cider, Hana pours the cider over ice cubes.

**Context2:** Because Ravi orders warm cider, Hana pours the cider over ice cubes.

**Target1:** Hana matches Ravi's order.

**Target2:** Hana misses Ravi's order.

Review: 12w / 12w; 4w / 4w. Matched role-swap control of RR04g swapping Hana and Ravi.

### RR05a (skill=`following_a_request` | sub=`binding_detail_match` | `maya_leo_draft_format` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`rr_follow_detail_format` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06d`)

**Context1:** Maya leaves a note requesting a paper copy. Leo prints out the draft for Maya.

**Context2:** Maya leaves a note requesting a digital copy. Leo prints out the draft for Maya.

**Target1:** Leo meets Maya's request.

**Target2:** Leo fails to meet Maya's request.

Review: 15w / 15w; 4w / 6w. Format/channel detail on paper vs digital draft; forward match for RR06d and parent for RR05i.

### RR05b (skill=`following_a_request` | sub=`binding_detail_match` | `nora_ben_parcel_timing` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`rr_follow_detail_parcel` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06b`)

**Context1:** Texted by Nora to drop the parcel off in the morning, Ben delivers it after dusk.

**Context2:** Texted by Nora to drop the parcel off in the morning, Ben delivers it at sunrise.

**Target1:** Ben gets Nora's text wrong.

**Target2:** Ben gets Nora's text right.

Review: 16w / 16w; 5w / 5w. Timing detail on morning parcel drop-off; T1 = missed; forward match for RR06b and parent for RR05j.

### RR05c (skill=`following_a_request` | sub=`binding_detail_match` | `hana_ravi_cafe_drink` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`rr_follow_detail_drink` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06f`)

**Context1:** "Please bring herbal tea," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.

**Context2:** "Please bring dark coffee," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.

**Target1:** Ravi brings the right drink for Hana.

**Target2:** Ravi brings the wrong drink for Hana.

Review: 17w / 17w; 7w / 7w. Item detail on cafe beverage (zero stem overlap); forward match for RR06f and parent for RR05k.

### RR05d (skill=`following_a_request` | sub=`binding_detail_match` | `kate_sam_store_groceries` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`rr_follow_detail_pantry` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate leaves a note to put the groceries in the dry pantry. Sam puts them in the cold fridge.

**Context2:** Kate leaves a note to put the groceries in the cold fridge. Sam puts them in the cold fridge.

**Target1:** Sam departs from Kate's note.

**Target2:** Sam sticks to Kate's note.

Review: 19w / 19w; 5w / 5w. Storage-location detail on unpacking groceries; T1 = missed; parent for RR05l.

### RR05e (skill=`following_a_request` | sub=`binding_detail_match` | `owen_priya_slide_channel` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/18, T:4/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`rr_follow_detail_channel` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Owen messages Priya for the study slides as an email attachment, and Priya emails the file.

**Context2:** Owen messages Priya for the study slides as an email attachment, and Priya hands over a thumb drive.

**Target1:** Priya honors Owen's message.

**Target2:** Priya misses the channel Owen specified.

Review: 16w / 18w; 4w / 6w. Delivery-channel detail on study slides.

### RR05f (skill=`following_a_request` | sub=`binding_detail_match` | `mia_omar_tent_spot` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`rr_follow_detail_tent` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** When Mia urges Omar to pitch the tent beside the creek, Omar stakes it on the ridge.

**Context2:** When Mia urges Omar to pitch the tent beside the creek, Omar stakes it near the water.

**Target1:** Omar falls short of Mia's instructions.

**Target2:** Omar comes through on Mia's instructions.

Review: 17w / 17w; 6w / 6w. Location detail on pitching a tent; T1 = missed.

### RR05g (skill=`following_a_request` | sub=`binding_detail_match` | `zara_ali_court_shoes` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`rr_follow_detail_shoes` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR06h`)

**Context1:** Zara calls out to Ali for tennis shoes, and Ali carries over court sneakers.

**Context2:** Zara calls out to Ali for tennis shoes, and Ali carries over hiking boots.

**Target1:** Ali matches what Zara called for.

**Target2:** Ali misses what Zara called for.

Review: 14w / 14w; 6w / 6w. Item detail on sports footwear; forward match for RR06h.

### RR05h (skill=`following_a_request` | sub=`binding_detail_match` | `rosa_kenji_friday_letter` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`rr_follow_detail_friday` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa emails Kenji to send the newsletter at week's end. Kenji sends it Monday morning.

**Context2:** Rosa emails Kenji to send the newsletter at week's end. Kenji sends it Friday afternoon.

**Target1:** Kenji gets the timing wrong for Rosa.

**Target2:** Kenji gets the timing right for Rosa.

Review: 15w / 15w; 7w / 7w. Timing detail on sending a newsletter; T1 = missed.

### RR05i (skill=`following_a_request` | sub=`binding_detail_match` | `maya_leo_draft_format` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/6 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`rr_follow_detail_format` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR05a` | parent=`RR05a`)

**Context1:** Maya left a note requesting a paper copy. Leo printed out the draft for Maya.

**Context2:** Maya left a note requesting a digital copy. Leo printed out the draft for Maya.

**Target1:** Leo met Maya's request.

**Target2:** Leo failed to meet Maya's request.

Review: 15w / 15w; 4w / 6w. Matched past-tense control of RR05a updating both contexts and targets.

### RR05j (skill=`following_a_request` | sub=`binding_detail_match` | `nora_ben_parcel_timing` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`rr_follow_detail_parcel` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR05b` | parent=`RR05b`)

**Context1:** Ben delivers it after dusk, texted by Nora to drop the parcel off in the morning.

**Context2:** Ben delivers it at sunrise, texted by Nora to drop the parcel off in the morning.

**Target1:** Ben gets Nora's text wrong.

**Target2:** Ben gets Nora's text right.

Review: 16w / 16w; 5w / 5w. Matched clause-order control of RR05b preserving exact word bags.

### RR05k (skill=`following_a_request` | sub=`binding_detail_match` | `hana_ravi_cafe_drink` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`rr_follow_detail_drink` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR05c` | parent=`RR05c`)

**Context1:** "Please bring herbal tea," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.

**Context2:** "Please bring dark coffee," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.

**Target1:** Ravi follows Hana's order.

**Target2:** Ravi misses Hana's order.

Review: 17w / 17w; 4w / 4w. Matched target-synonym control of RR05c.

### RR05l (skill=`following_a_request` | sub=`binding_detail_match` | `kate_sam_store_groceries` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`household` | regularity_id=`rr_follow_detail_pantry` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_action` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR05d` | parent=`RR05d`)

**Context1:** Using a blue pen, Kate writes to put groceries in the pantry. Sam puts them in the fridge.

**Context2:** Using a blue pen, Kate writes to put groceries in the fridge. Sam puts them in the fridge.

**Target1:** Sam departs from Kate's note.

**Target2:** Sam sticks to Kate's note.

Review: 18w / 18w; 5w / 5w. Matched irrelevant-change control adding a blue pen.

### RR06a (skill=`following_a_request` | sub=`following_request_reverse` | `eli_zara_practice_net_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`rr_follow_opposite_net` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR04b`)

**Context1:** Eli messaged Zara to lower the practice net, and Zara ignored Eli's message.

**Context2:** Eli messaged Zara to lower the practice net, and Zara carried out Eli's message.

**Target1:** Zara cranked the net up.

**Target2:** Zara cranked the net down.

Review: 13w / 14w; 5w / 5w. Reverse opposite-action link to RR04b; T1 = non-fulfillment; parent for RR06i.

### RR06b (skill=`following_a_request` | sub=`following_request_reverse` | `nora_ben_parcel_timing_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`rr_follow_detail_parcel` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR05b`)

**Context1:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text right.

**Context2:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text wrong.

**Target1:** Ben delivered the parcel at sunrise.

**Target2:** Ben delivered the parcel after dusk.

Review: 16w / 16w; 6w / 6w. Reverse timing-detail link to RR05b; parent for RR06j.

### RR06c (skill=`following_a_request` | sub=`following_request_reverse` | `kate_sam_kitchen_window_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`rr_follow_opposite_window` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR04a`)

**Context1:** When Kate called out for Sam to open the kitchen window, Sam broke with Kate's call.

**Context2:** When Kate called out for Sam to open the kitchen window, Sam followed Kate's call.

**Target1:** Sam pulled the sash shut.

**Target2:** Sam pushed the sash wide.

Review: 16w / 15w; 5w / 5w. Fronted when-clause reverse opposite-action link to RR04a; T1 = non-fulfillment; parent for RR06k.

### RR06d (skill=`following_a_request` | sub=`following_request_reverse` | `maya_leo_draft_format_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`rr_follow_detail_format` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR05a`)

**Context1:** Maya left a note asking for a paper copy of the draft, and Leo followed Maya's note.

**Context2:** Maya left a note asking for a paper copy of the draft, and Leo missed Maya's note.

**Target1:** Leo printed out the draft.

**Target2:** Leo emailed a digital draft.

Review: 17w / 17w; 5w / 5w. Compound reverse format-detail link to RR05a; parent for RR06l.

### RR06e (skill=`following_a_request` | sub=`following_request_reverse` | `omar_mia_campfire_embers_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/7 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`rr_follow_opposite_embers` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR04e`)

**Context1:** Omar called out for Mia to put out the campfire. Mia did what Omar called for.

**Context2:** Omar called out for Mia to put out the campfire. Mia acted opposite to Omar's call.

**Target1:** Mia poured water over the coals.

**Target2:** Mia piled dry kindling onto the coals.

Review: 16w / 16w; 6w / 7w. Two-sentence reverse opposite-action link to RR04e.

### RR06f (skill=`following_a_request` | sub=`following_request_reverse` | `hana_ravi_cafe_drink_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`rr_follow_detail_drink` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR05c`)

**Context1:** Told by Hana to bring herbal tea, Ravi brought the wrong drink for Hana.

**Context2:** Told by Hana to bring herbal tea, Ravi brought the right drink for Hana.

**Target1:** Ravi served a mug of dark coffee.

**Target2:** Ravi served a mug of chamomile.

Review: 14w / 14w; 7w / 6w. Participial passive reverse item-detail link to RR05c; T1 = missed.

### RR06g (skill=`following_a_request` | sub=`following_request_reverse` | `rosa_kenji_lecture_audio_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`rr_follow_opposite_audio` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR04d`)

**Context1:** Rosa urged Kenji to quiet the lecture audio, and Kenji skipped Rosa's plea.

**Context2:** Rosa urged Kenji to quiet the lecture audio, and Kenji honored Rosa's plea.

**Target1:** Kenji boosted the sound.

**Target2:** Kenji lowered the sound.

Review: 13w / 13w; 4w / 4w. Compound reverse opposite-action link to RR04d; T1 = non-fulfillment.

### RR06h (skill=`following_a_request` | sub=`following_request_reverse` | `zara_ali_court_shoes_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`rr_follow_detail_shoes` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`RR05g`)

**Context1:** Zara called out to Ali for tennis shoes, and Ali matched what Zara called for.

**Context2:** Zara called out to Ali for tennis shoes, and Ali missed what Zara called for.

**Target1:** Ali brought court sneakers.

**Target2:** Ali brought hiking boots.

Review: 15w / 15w; 4w / 4w. Compound reverse item-detail link to RR05g.

### RR06i (skill=`following_a_request` | sub=`following_request_reverse` | `eli_zara_practice_net_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | control=`tense` | tense=`present` | setting=`sport_recreation` | regularity_id=`rr_follow_opposite_net` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR06a` | parent=`RR06a`)

**Context1:** Eli messages Zara to lower the practice net, and Zara ignores Eli's message.

**Context2:** Eli messages Zara to lower the practice net, and Zara carries out Eli's message.

**Target1:** Zara cranks the net up.

**Target2:** Zara cranks the net down.

Review: 13w / 14w; 5w / 5w. Matched present-tense control of RR06a updating both contexts and targets.

### RR06j (skill=`following_a_request` | sub=`following_request_reverse` | `nora_ben_parcel_timing_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`rr_follow_detail_parcel` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR06b` | parent=`RR06b`)

**Context1:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text right.

**Context2:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text wrong.

**Target1:** Ben dropped it off at dawn.

**Target2:** Ben dropped it off at night.

Review: 16w / 16w; 6w / 6w. Matched target-synonym control of RR06b.

### RR06k (skill=`following_a_request` | sub=`following_request_reverse` | `kate_sam_kitchen_window_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`rr_follow_opposite_window` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR06c` | parent=`RR06c`)

**Context1:** Sam broke with Kate's call when Kate called out for Sam to open the kitchen window.

**Context2:** Sam followed Kate's call when Kate called out for Sam to open the kitchen window.

**Target1:** Sam pulled the sash shut.

**Target2:** Sam pushed the sash wide.

Review: 16w / 15w; 5w / 5w. Matched clause-order control of RR06c preserving exact word bags.

### RR06l (skill=`following_a_request` | sub=`following_request_reverse` | `maya_leo_draft_format_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`workplace` | regularity_id=`rr_follow_detail_format` | queried_property=`observed_conduct` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`RR06d` | parent=`RR06d`)

**Context1:** Using a yellow sticky note, Maya wrote for a paper copy, and Leo followed Maya's note.

**Context2:** Using a yellow sticky note, Maya wrote for a paper copy, and Leo missed Maya's note.

**Target1:** Leo printed out the draft.

**Target2:** Leo emailed a digital draft.

Review: 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a yellow sticky note.

### RR07a (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_aligned` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`rr_fulfill_vs_reply_cider` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`RR07` | row_factor=`aligned` | column_factor=`base_order` | matched=`RR07b`)

**Context1:** Maya ordered a cold drink. After agreeing to bring one, Leo delivered iced cider.

**Context2:** Maya ordered a cold drink. After refusing to bring one, Leo delivered hot cider.

**Target1:** Leo got Maya's drink order right.

**Target2:** Leo got Maya's drink order wrong.

Review: 14w / 14w; 6w / 6w. Grid RR07 aligned cell, reply first; parent for RR07c.

### RR07b (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_conflicting` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`rr_fulfill_vs_reply_cider` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`RR07` | row_factor=`conflicting` | column_factor=`base_order` | matched=`RR07a`)

**Context1:** Maya ordered a cold drink. After refusing to bring one, Leo delivered iced cider.

**Context2:** Maya ordered a cold drink. After agreeing to bring one, Leo delivered hot cider.

**Target1:** Leo got Maya's drink order right.

**Target2:** Leo got Maya's drink order wrong.

Review: 14w / 14w; 6w / 6w. Grid RR07 conflicting cell, reply first; parent for RR07d.

### RR07c (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_aligned` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`rr_fulfill_vs_reply_cider` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`RR07` | row_factor=`aligned` | column_factor=`reordered` | matched=`RR07a` | parent=`RR07a`)

**Context1:** Maya ordered a cold drink. Leo delivered iced cider after agreeing to bring one.

**Context2:** Maya ordered a cold drink. Leo delivered hot cider after refusing to bring one.

**Target1:** Leo got Maya's drink order right.

**Target2:** Leo got Maya's drink order wrong.

Review: 14w / 14w; 6w / 6w. Grid RR07 aligned cell, action first preserving exact word bags.

### RR07d (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_conflicting` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`rr_fulfill_vs_reply_cider` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`RR07` | row_factor=`conflicting` | column_factor=`reordered` | matched=`RR07b` | parent=`RR07b`)

**Context1:** Maya ordered a cold drink. Leo delivered iced cider after refusing to bring one.

**Context2:** Maya ordered a cold drink. Leo delivered hot cider after agreeing to bring one.

**Target1:** Leo got Maya's drink order right.

**Target2:** Leo got Maya's drink order wrong.

Review: 14w / 14w; 6w / 6w. Grid RR07 conflicting cell, action first preserving exact word bags.

### RR07e (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `kate_sam_gate_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`rr_gate_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Kate texted Sam to bolt the patio gate. Sam promised to do it yet left the gate open.

**Context2:** Kate texted Sam to bolt the patio gate. Sam refused to do it yet bolted the gate shut.

**Target1:** Sam failed to follow Kate's text.

**Target2:** Sam carried out Kate's text.

Review: 18w / 18w; 6w / 5w. Conflicting promise-then-open vs refuse-then-bolt on patio gate; T1 = non-fulfillment; parent for RR07k.

### RR07f (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `priya_owen_draft_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`rr_draft_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Priya messaged Owen for the draft by email. After declining to email it, Owen emailed the file.

**Context2:** Priya messaged Owen for the draft by email. After agreeing to email it, Owen left printed pages instead.

**Target1:** Owen matched Priya's message.

**Target2:** Owen missed Priya's message.

Review: 17w / 18w; 4w / 4w. Conflicting decline-then-email vs agree-then-print on draft delivery; parent for RR07l.

### RR07g (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `nora_ben_board_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`rr_board_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Nora urged Ben not to erase the lab board. Ben promised to leave it alone yet wiped it clean.

**Context2:** Nora urged Ben not to erase the lab board. Ben refused to leave it alone yet kept it untouched.

**Target1:** Ben broke with Nora's plea.

**Target2:** Ben honored Nora's plea.

Review: 19w / 19w; 5w / 4w. Conflicting refrain promise-then-wipe vs refuse-then-keep; T1 = non-fulfillment; parent for RR07m.

### RR07h (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `omar_mia_embers_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`rr_embers_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** After declining to douse the campfire Omar called about, Mia poured water over the coals anyway.

**Context2:** After agreeing to douse the campfire Omar called about, Mia piled dry kindling on the coals instead.

**Target1:** Mia followed Omar's call.

**Target2:** Mia skipped Omar's call.

Review: 16w / 17w; 4w / 4w. Conflicting decline-then-douse vs agree-then-stoke on campfire.

### RR07i (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `clara_jude_parcel_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`rr_parcel_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Clara left a note to deliver the parcel at dawn. Jude agreed yet delivered it after dusk.

**Context2:** Clara left a note to deliver the parcel at dawn. Jude refused yet delivered it at sunrise.

**Target1:** Jude missed the timing Clara noted.

**Target2:** Jude met the timing Clara noted.

Review: 17w / 17w; 6w / 6w. Conflicting agree-then-late vs refuse-then-on-time parcel delivery; T1 = non-fulfillment.

### RR07j (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `zara_ali_net_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`rr_net_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara messaged Ali to lower the net. Turning it down at first, Ali still cranked the net down.

**Context2:** Zara messaged Ali to lower the net. Signing on at first, Ali still cranked the net up.

**Target1:** Ali came through on Zara's message.

**Target2:** Ali fell short of Zara's message.

Review: 18w / 17w; 6w / 6w. Conflicting decline-then-lower vs accept-then-raise on practice net.

### RR07k (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `kate_sam_gate_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/5 | control=`tense` | cue_alignment=`conflicting` | tense=`present` | setting=`household` | regularity_id=`rr_gate_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`RR07e` | parent=`RR07e`)

**Context1:** Kate texts Sam to bolt the patio gate. Sam promises to do it yet leaves the gate open.

**Context2:** Kate texts Sam to bolt the patio gate. Sam refuses to do it yet bolts the gate shut.

**Target1:** Sam fails to follow Kate's text.

**Target2:** Sam carries out Kate's text.

Review: 18w / 18w; 6w / 5w. Matched present-tense control of RR07e updating both contexts and targets.

### RR07l (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `priya_owen_draft_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`rr_draft_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`RR07f` | parent=`RR07f`)

**Context1:** Priya messaged Owen for the draft by email. After declining to email it, Owen emailed the file.

**Context2:** Priya messaged Owen for the draft by email. After agreeing to email it, Owen left printed pages instead.

**Target1:** Owen followed Priya's delivery instructions.

**Target2:** Owen ignored Priya's delivery instructions.

Review: 17w / 18w; 5w / 5w. Matched target-synonym control of RR07f.

### RR07m (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `nora_ben_board_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:5/4 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`rr_board_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`RR07g` | parent=`RR07g`)

**Context1:** Holding a marker, Ben promised Nora not to erase the board yet wiped it clean.

**Context2:** Holding a marker, Ben refused Nora's plea not to erase the board yet kept it untouched.

**Target1:** Ben broke with Nora's plea.

**Target2:** Ben honored Nora's plea.

Review: 15w / 16w; 5w / 4w. Matched irrelevant-change control adding a marker.

### RR07n (skill=`request_cue_dissociation` | sub=`fulfillment_vs_verbal_reply` | `clara_jude_parcel_reply_conflict` | design=`action_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`role_swap` | role_swap=`swapped` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`rr_parcel_vs_reply` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`RR07i` | parent=`RR07i`)

**Context1:** Jude left a note to deliver the parcel at dawn. Clara agreed yet delivered it after dusk.

**Context2:** Jude left a note to deliver the parcel at dawn. Clara refused yet delivered it at sunrise.

**Target1:** Clara missed the timing Jude noted.

**Target2:** Clara met the timing Jude noted.

Review: 17w / 17w; 6w / 6w. Matched role-swap control of RR07i swapping Clara and Jude.

### RR08a (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_aligned` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`rr_request_vs_habit_format` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`RR08` | row_factor=`aligned` | column_factor=`base_order` | matched=`RR08b`)

**Context1:** Maya messaged Owen for an online file. Maya usually prefers online files. Owen emailed the PDF.

**Context2:** Maya messaged Owen for a paper copy. Maya usually prefers paper copies. Owen emailed the PDF.

**Target1:** Owen matched Maya's message.

**Target2:** Owen missed Maya's message.

Review: 16w / 16w; 4w / 4w. Grid RR08 aligned cell, request first; parent for RR08c.

### RR08b (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_conflicting` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`rr_request_vs_habit_format` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`RR08` | row_factor=`conflicting` | column_factor=`base_order` | matched=`RR08a`)

**Context1:** Maya messaged Owen for an online file. Maya usually prefers paper copies. Owen emailed the PDF.

**Context2:** Maya messaged Owen for a paper copy. Maya usually prefers online files. Owen emailed the PDF.

**Target1:** Owen matched Maya's message.

**Target2:** Owen missed Maya's message.

Review: 16w / 16w; 4w / 4w. Grid RR08 conflicting cell, request first; parent for RR08d.

### RR08c (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_aligned` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`rr_request_vs_habit_format` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`RR08` | row_factor=`aligned` | column_factor=`reordered` | matched=`RR08a` | parent=`RR08a`)

**Context1:** Maya usually prefers online files. Maya messaged Owen for an online file. Owen emailed the PDF.

**Context2:** Maya usually prefers paper copies. Maya messaged Owen for a paper copy. Owen emailed the PDF.

**Target1:** Owen matched Maya's message.

**Target2:** Owen missed Maya's message.

Review: 16w / 16w; 4w / 4w. Grid RR08 aligned cell, habit first preserving exact word bags.

### RR08d (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_conflicting` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`rr_request_vs_habit_format` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`RR08` | row_factor=`conflicting` | column_factor=`reordered` | matched=`RR08b` | parent=`RR08b`)

**Context1:** Maya usually prefers paper copies. Maya messaged Owen for an online file. Owen emailed the PDF.

**Context2:** Maya usually prefers online files. Maya messaged Owen for a paper copy. Owen emailed the PDF.

**Target1:** Owen matched Maya's message.

**Target2:** Owen missed Maya's message.

Review: 16w / 16w; 4w / 4w. Grid RR08 conflicting cell, habit first preserving exact word bags.

### RR08e (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `hana_ravi_drink_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`rr_drink_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Hana usually drinks coffee, yet here Hana ordered tea. Ravi brought Hana a mug of coffee.

**Context2:** Hana usually drinks tea, yet here Hana ordered coffee. Ravi brought Hana a mug of coffee.

**Target1:** Ravi got Hana's order wrong.

**Target2:** Ravi got Hana's order right.

Review: 16w / 16w; 5w / 5w. Conflicting usual beverage habit vs today's order; T1 = missed; parent for RR08k.

### RR08f (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `nora_ben_drop_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`rr_drop_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Nora normally takes evening deliveries, yet this time Nora texted Ben for dawn drop-off. Ben delivered at sunrise.

**Context2:** Nora normally takes morning deliveries, yet this time Nora texted Ben for night drop-off. Ben delivered at sunrise.

**Target1:** Ben honored Nora's text.

**Target2:** Ben missed Nora's text.

Review: 18w / 18w; 4w / 4w. Conflicting delivery routine vs current texted timing; parent for RR08l.

### RR08g (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `zara_ali_shoes_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`rr_shoes_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara routinely wears court sneakers, yet Zara called out for trail boots. Ali carried over court sneakers.

**Context2:** Zara routinely wears trail boots, yet Zara called out for court sneakers. Ali carried over court sneakers.

**Target1:** Ali departed from Zara's call.

**Target2:** Ali stuck to Zara's call.

Review: 17w / 17w; 5w / 5w. Conflicting footwear habit vs explicit call-out; T1 = missed; parent for RR08m.

### RR08h (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `kate_sam_window_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`rr_window_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Kate typically keeps the window shut. Now Kate urges Sam to open it, and Sam pushes it wide.

**Context2:** Kate typically keeps the window open. Now Kate urges Sam to shut it, and Sam pushes it wide.

**Target1:** Sam carried out Kate's plea.

**Target2:** Sam broke with Kate's plea.

Review: 18w / 18w; 5w / 5w. Conflicting usual window habit vs today's explicit request.

### RR08i (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `rosa_kenji_notes_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`rr_notes_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Rosa generally studies from printed notes, yet this week Rosa emailed Kenji for slides. Kenji handed over printed sheets.

**Context2:** Rosa generally studies from emailed slides, yet this week Rosa emailed Kenji for notes. Kenji handed over printed sheets.

**Target1:** Kenji fell short of Rosa's email.

**Target2:** Kenji came through on Rosa's email.

Review: 19w / 19w; 6w / 6w. Conflicting study-format habit vs current email; T1 = missed.

### RR08j (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `mia_omar_camp_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:20/19, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`rr_camp_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Mia usually camps on high ridges. Tonight Mia asked Omar to pitch by the creek, and Omar staked near water.

**Context2:** Mia usually camps near creeks. Tonight Mia asked Omar to pitch on the ridge, and Omar staked near water.

**Target1:** Omar followed Mia's instructions.

**Target2:** Omar ignored Mia's instructions.

Review: 20w / 19w; 4w / 4w. Conflicting usual camp-site preference vs today's explicit request.

### RR08k (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `hana_ravi_drink_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`present` | setting=`shop_cafe` | regularity_id=`rr_drink_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`RR08e` | parent=`RR08e`)

**Context1:** Hana usually drinks coffee, yet here Hana orders tea. Ravi brings Hana a mug of coffee.

**Context2:** Hana usually drinks tea, yet here Hana orders coffee. Ravi brings Hana a mug of coffee.

**Target1:** Ravi gets Hana's order wrong.

**Target2:** Ravi gets Hana's order right.

Review: 16w / 16w; 5w / 5w. Matched present-tense control of RR08e updating both contexts and targets.

### RR08l (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `nora_ben_drop_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`rr_drop_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`RR08f` | parent=`RR08f`)

**Context1:** Nora normally takes evening deliveries, yet this time Nora texted Ben for dawn drop-off. Ben delivered at sunrise.

**Context2:** Nora normally takes morning deliveries, yet this time Nora texted Ben for night drop-off. Ben delivered at sunrise.

**Target1:** Ben met Nora's delivery timing.

**Target2:** Ben missed Nora's delivery timing.

Review: 18w / 18w; 5w / 5w. Matched target-synonym control of RR08f.

### RR08m (skill=`request_cue_dissociation` | sub=`current_request_vs_usual_habit` | `zara_ali_shoes_habit_conflict` | design=`request_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`sport_recreation` | regularity_id=`rr_shoes_vs_habit` | queried_property=`request_fulfillment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`RR08g` | parent=`RR08g`)

**Context1:** Carrying a gym bag, Ali brought court sneakers after Zara—who routinely wears sneakers—called out for boots.

**Context2:** Carrying a gym bag, Ali brought court sneakers after Zara—who routinely wears boots—called out for sneakers.

**Target1:** Ali departed from Zara's call.

**Target2:** Ali stuck to Zara's call.

Review: 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a gym bag.

## Family: `agreement_and_disagreement` (64 scenes, 102 pairs)

### AD01a (skill=`comparing_positions` | sub=`proposal_positions` | `maya_leo_evening_shift` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ad_prop_evening_shift` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03a`)

**Context1:** Maya backs keeping the evening shift. Leo pushes to preserve the late shift.

**Context2:** Maya backs keeping the evening shift. Leo pushes to scrap the late shift.

**Target1:** Maya and Leo agree on the shift.

**Target2:** Maya and Leo disagree on the shift.

Review: 13w / 13w; 7w / 7w. Two-sentence frame on evening shift policy; forward match for AD03a and parent for AD01i.

### AD01b (skill=`comparing_positions` | sub=`proposal_positions` | `nora_ben_old_hedge` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`ad_prop_old_hedge` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03c`)

**Context1:** While Nora backs tearing out the old hedge, Ben argues for leaving the bushes intact.

**Context2:** While Nora backs tearing out the old hedge, Ben argues for clearing the bushes away.

**Target1:** Nora and Ben take opposing sides.

**Target2:** Nora and Ben share the same view.

Review: 15w / 15w; 6w / 7w. Fronted while-clause on removing the hedge; T1 = disagree; forward match for AD03c and parent for AD01j.

### AD01c (skill=`comparing_positions` | sub=`proposal_positions` | `clara_jude_online_exam` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:9/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ad_prop_online_exam` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03e`)

**Context1:** Clara pitches an online final exam, and Jude votes for remote testing.

**Context2:** Clara pitches an online final exam, and Jude votes for classroom testing.

**Target1:** Clara and Jude see eye to eye on format.

**Target2:** Clara and Jude are split on format.

Review: 12w / 12w; 9w / 7w. Compound sentence on exam format; forward match for AD03e and parent for AD01k.

### AD01d (skill=`comparing_positions` | sub=`proposal_positions` | `omar_mia_ridge_loop` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ad_prop_ridge_loop` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Choosing between two hiking loops, Omar backs the high ridge and Mia backs the low valley.

**Context2:** Choosing between two hiking loops, Omar backs the high ridge and Mia backs the upper crest.

**Target1:** Omar and Mia back rival routes.

**Target2:** Omar and Mia back one route.

Review: 16w / 16w; 6w / 6w. Participial opener on trail route choice; T1 = disagree; parent for AD01l.

### AD01e (skill=`comparing_positions` | sub=`proposal_positions` | `zara_ali_bike_lanes` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ad_prop_bike_lanes` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** On the street redesign, Zara advocates building bike lanes, and Ali supports adding cycling paths.

**Context2:** On the street redesign, Zara advocates building bike lanes, and Ali supports keeping curb parking.

**Target1:** Zara and Ali align on the redesign.

**Target2:** Zara and Ali clash on the redesign.

Review: 15w / 15w; 7w / 7w. Fronted topic opener on street redesign; parent for AD01m.

### AD01f (skill=`comparing_positions` | sub=`proposal_positions` | `hana_ravi_cafe_hours` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ad_prop_cafe_hours` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana proposes closing the bakery earlier at night. Ravi argues for staying open past midnight.

**Context2:** Hana proposes closing the bakery earlier at night. Ravi argues for shutting the doors sooner.

**Target1:** Hana and Ravi hold clashing views on hours.

**Target2:** Hana and Ravi hold matching views on hours.

Review: 15w / 15w; 8w / 8w. Two-sentence frame on cafe hours; T1 = disagree.

### AD01g (skill=`comparing_positions` | sub=`proposal_positions` | `amina_rosa_practice_turf` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ad_prop_practice_turf` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03g`)

**Context1:** Amina supports moving soccer drills to synthetic turf, and Rosa endorses switching to artificial turf.

**Context2:** Amina supports moving soccer drills to synthetic turf, and Rosa endorses staying on natural grass.

**Target1:** Amina and Rosa are in accord.

**Target2:** Amina and Rosa are at odds.

Review: 15w / 15w; 6w / 6w. Compound sentence on practice field surface; forward match for AD03g.

### AD01h (skill=`comparing_positions` | sub=`proposal_positions` | `eli_kenji_merge_letters` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ad_prop_merge_letters` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** After Eli suggests merging the two newsletters into one, Kenji argues to keep them separate.

**Context2:** After Eli suggests merging the two newsletters into one, Kenji argues to fold them together.

**Target1:** Eli and Kenji disagree on merging.

**Target2:** Eli and Kenji agree on merging.

Review: 15w / 15w; 6w / 6w. Fronted after-clause on newsletter merger; T1 = disagree.

### AD01i (skill=`comparing_positions` | sub=`proposal_positions` | `maya_leo_evening_shift` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ad_prop_evening_shift` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD01a` | parent=`AD01a`)

**Context1:** Maya backed keeping the evening shift. Leo pushed to preserve the late shift.

**Context2:** Maya backed keeping the evening shift. Leo pushed to scrap the late shift.

**Target1:** Maya and Leo agreed on the shift.

**Target2:** Maya and Leo disagreed on the shift.

Review: 13w / 13w; 7w / 7w. Matched past-tense control of AD01a updating both contexts and targets.

### AD01j (skill=`comparing_positions` | sub=`proposal_positions` | `nora_ben_old_hedge` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/7 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`ad_prop_old_hedge` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD01b` | parent=`AD01b`)

**Context1:** Ben argues for leaving the bushes intact while Nora backs tearing out the old hedge.

**Context2:** Ben argues for clearing the bushes away while Nora backs tearing out the old hedge.

**Target1:** Nora and Ben take opposing sides.

**Target2:** Nora and Ben share the same view.

Review: 15w / 15w; 6w / 7w. Matched clause-order control of AD01b preserving exact word bags.

### AD01k (skill=`comparing_positions` | sub=`proposal_positions` | `clara_jude_online_exam` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`school_study` | regularity_id=`ad_prop_online_exam` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD01c` | parent=`AD01c`)

**Context1:** Clara pitches an online final exam, and Jude votes for remote testing.

**Context2:** Clara pitches an online final exam, and Jude votes for classroom testing.

**Target1:** Clara and Jude endorse one format.

**Target2:** Clara and Jude endorse rival formats.

Review: 12w / 12w; 6w / 6w. Matched target-synonym control of AD01c.

### AD01l (skill=`comparing_positions` | sub=`proposal_positions` | `omar_mia_ridge_loop` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`outdoor_nature` | regularity_id=`ad_prop_ridge_loop` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD01d` | parent=`AD01d`)

**Context1:** Checking a paper map, Omar backs the high ridge and Mia backs the low valley.

**Context2:** Checking a paper map, Omar backs the high ridge and Mia backs the upper crest.

**Target1:** Omar and Mia back rival routes.

**Target2:** Omar and Mia back one route.

Review: 15w / 15w; 6w / 6w. Matched irrelevant-change control adding a paper map.

### AD01m (skill=`comparing_positions` | sub=`proposal_positions` | `zara_ali_bike_lanes` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:9/9 | control=`target_form` | target_form=`negated` | setting=`street_transit` | regularity_id=`ad_prop_bike_lanes` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD01e` | parent=`AD01e`)

**Context1:** On the street redesign, Zara advocates building bike lanes, and Ali supports adding cycling paths.

**Context2:** On the street redesign, Zara advocates building bike lanes, and Ali supports keeping curb parking.

**Target1:** Zara and Ali do not clash on the redesign.

**Target2:** Zara and Ali do not align on the redesign.

Review: 15w / 15w; 9w / 9w. Matched negated-target control of AD01e with zero negation in contexts.

### AD01n (skill=`comparing_positions` | sub=`proposal_positions` | `amina_rosa_practice_turf` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`role_swap` | role_swap=`swapped` | setting=`sport_recreation` | regularity_id=`ad_prop_practice_turf` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD01g` | parent=`AD01g`)

**Context1:** Rosa supports moving soccer drills to synthetic turf, and Amina endorses switching to artificial turf.

**Context2:** Rosa supports moving soccer drills to synthetic turf, and Amina endorses staying on natural grass.

**Target1:** Rosa and Amina are in accord.

**Target2:** Rosa and Amina are at odds.

Review: 15w / 15w; 6w / 6w. Matched role-swap control of AD01g swapping Amina and Rosa.

### AD02a (skill=`comparing_positions` | sub=`factual_accounts` | `kate_sam_shuttle_time` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ad_fact_shuttle_time` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03b`)

**Context1:** Kate reports that the shuttle departed early. Sam states that the bus left ahead of time.

**Context2:** Kate reports that the shuttle departed early. Sam states that the bus left behind schedule.

**Target1:** Kate and Sam give matching accounts.

**Target2:** Kate and Sam give conflicting accounts.

Review: 16w / 15w; 6w / 6w. Two-sentence frame on shuttle departure; forward match for AD03b and parent for AD02i.

### AD02b (skill=`comparing_positions` | sub=`factual_accounts` | `owen_priya_trail_bridge` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ad_fact_trail_bridge` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03d`)

**Context1:** Describing the trail bridge, Owen claims the crossing was shut, and Priya reports the crossing was open.

**Context2:** Describing the trail bridge, Owen claims the crossing was shut, and Priya reports the crossing was closed.

**Target1:** Owen and Priya tell clashing stories.

**Target2:** Owen and Priya tell matching stories.

Review: 17w / 17w; 6w / 6w. Participial opener on trail bridge status; T1 = conflict; forward match for AD03d and parent for AD02j.

### AD02c (skill=`comparing_positions` | sub=`factual_accounts` | `rosa_kenji_stove_burner` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/9 | tier=`simple_baseline` | setting=`household` | regularity_id=`ad_fact_stove_burner` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa states that the gas burner stayed lit, and Kenji notes that the flame kept burning.

**Context2:** Rosa states that the gas burner stayed lit, and Kenji notes that the burner was off.

**Target1:** Rosa and Kenji agree on the burner.

**Target2:** Rosa and Kenji contradict each other on the burner.

Review: 16w / 16w; 7w / 9w. Compound sentence on stove burner state; parent for AD02k.

### AD02d (skill=`comparing_positions` | sub=`factual_accounts` | `clara_jude_file_time` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ad_fact_file_time` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03h`)

**Context1:** Recalling the memo, Clara insists it went out before midday. Jude maintains it went out after lunch.

**Context2:** Recalling the memo, Clara insists it went out before midday. Jude maintains it went out at breakfast.

**Target1:** Jude's account clashes with Clara's.

**Target2:** Jude's account aligns with Clara's.

Review: 17w / 17w; 5w / 5w. Participial opener on memo send time; T1 = conflict; forward match for AD03h and parent for AD02l.

### AD02e (skill=`comparing_positions` | sub=`factual_accounts` | `amina_ali_lecture_held` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ad_fact_lecture_held` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Amina reports that Thursday's seminar was canceled, and Ali says the class was called off.

**Context2:** Amina reports that Thursday's seminar was canceled, and Ali says the class went ahead.

**Target1:** Amina and Ali concur on the seminar.

**Target2:** Amina and Ali differ on the seminar.

Review: 15w / 14w; 7w / 7w. Compound sentence on whether seminar took place.

### AD02f (skill=`comparing_positions` | sub=`factual_accounts` | `hana_ravi_rye_stock` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ad_fact_rye_stock` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD03f`)

**Context1:** About the morning shelf, Hana claims rye bread sold out while Ravi says several loaves remained.

**Context2:** About the morning shelf, Hana claims rye bread sold out while Ravi says zero loaves remained.

**Target1:** Hana and Ravi disagree on the stock.

**Target2:** Hana and Ravi agree on the stock.

Review: 16w / 16w; 7w / 7w. Fronted topic opener on bakery rye stock; T1 = conflict; forward match for AD03f.

### AD02g (skill=`comparing_positions` | sub=`factual_accounts` | `omar_mia_match_result` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/4 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ad_fact_match_result` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** In a no-tie cup match, Omar states the home squad won, and Mia says they claimed victory.

**Context2:** In a no-tie cup match, Omar states the home squad won, and Mia says they suffered defeat.

**Target1:** Mia backs up Omar's report.

**Target2:** Mia contradicts Omar's report.

Review: 17w / 17w; 5w / 4w. Fronted setting on no-tie match result.

### AD02h (skill=`comparing_positions` | sub=`factual_accounts` | `maya_leo_porch_box` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ad_fact_porch_box` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Maya notes that the porch parcel stayed dry. Leo claims the storm drenched the box.

**Context2:** Maya notes that the porch parcel stayed dry. Leo claims the storm missed the box.

**Target1:** Maya and Leo give clashing reports.

**Target2:** Maya and Leo give matching reports.

Review: 15w / 15w; 6w / 6w. Two-sentence frame on porch parcel condition; T1 = conflict.

### AD02i (skill=`comparing_positions` | sub=`factual_accounts` | `kate_sam_shuttle_time` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`ad_fact_shuttle_time` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD02a` | parent=`AD02a`)

**Context1:** Sam states that the bus left ahead of time. Kate reports that the shuttle departed early.

**Context2:** Sam states that the bus left behind schedule. Kate reports that the shuttle departed early.

**Target1:** Kate and Sam give matching accounts.

**Target2:** Kate and Sam give conflicting accounts.

Review: 16w / 15w; 6w / 6w. Matched clause-order control of AD02a preserving exact word bags.

### AD02j (skill=`comparing_positions` | sub=`factual_accounts` | `owen_priya_trail_bridge` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ad_fact_trail_bridge` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD02b` | parent=`AD02b`)

**Context1:** Describing the trail bridge, Owen claimed the crossing was shut, and Priya reported the crossing was open.

**Context2:** Describing the trail bridge, Owen claimed the crossing was shut, and Priya reported the crossing was closed.

**Target1:** Owen and Priya told clashing stories.

**Target2:** Owen and Priya told matching stories.

Review: 17w / 17w; 6w / 6w. Matched past-tense control of AD02b updating both contexts and targets.

### AD02k (skill=`comparing_positions` | sub=`factual_accounts` | `rosa_kenji_stove_burner` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`ad_fact_stove_burner` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD02c` | parent=`AD02c`)

**Context1:** Rosa states that the gas burner stayed lit, and Kenji notes that the flame kept burning.

**Context2:** Rosa states that the gas burner stayed lit, and Kenji notes that the burner was off.

**Target1:** Rosa and Kenji give matching reports.

**Target2:** Rosa and Kenji give conflicting reports.

Review: 16w / 16w; 6w / 6w. Matched target-synonym control of AD02c.

### AD02l (skill=`comparing_positions` | sub=`factual_accounts` | `clara_jude_file_time` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`workplace` | regularity_id=`ad_fact_file_time` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD02d` | parent=`AD02d`)

**Context1:** Holding a folder, Clara insists the memo went out before midday. Jude maintains it went out after lunch.

**Context2:** Holding a folder, Clara insists the memo went out before midday. Jude maintains it went out at breakfast.

**Target1:** Jude's account clashes with Clara's.

**Target2:** Jude's account aligns with Clara's.

Review: 18w / 18w; 5w / 5w. Matched irrelevant-change control adding a folder.

### AD03a (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `maya_leo_evening_shift_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ad_prop_evening_shift` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD01a`)

**Context1:** Maya backed keeping the evening shift, and Leo agreed with Maya on the shift.

**Context2:** Maya backed keeping the evening shift, and Leo disagreed with Maya on the shift.

**Target1:** Leo pushed to preserve the late shift.

**Target2:** Leo pushed to scrap the late shift.

Review: 14w / 14w; 7w / 7w. Reverse proposal link to AD01a (`agreed` vs `disagreed`); parent for AD03i.

### AD03b (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `kate_sam_shuttle_time_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:8/9 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ad_fact_shuttle_time` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD02a`)

**Context1:** Kate reported that the shuttle departed early. Sam gave a conflicting account of the departure.

**Context2:** Kate reported that the shuttle departed early. Sam gave a matching account of the departure.

**Target1:** Sam stated that the bus left behind schedule.

**Target2:** Sam stated that the bus left ahead of time.

Review: 15w / 15w; 8w / 9w. Reverse factual link to AD02a (`conflicting` vs `matching`); T1 = disagree; parent for AD03j.

### AD03c (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `nora_ben_old_hedge_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`ad_prop_old_hedge` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD01b`)

**Context1:** Nora favored tearing out the old hedge, and Ben took the opposing side.

**Context2:** Nora favored tearing out the old hedge, and Ben shared the same view.

**Target1:** Ben argued for leaving the bushes intact.

**Target2:** Ben argued for clearing the bushes away.

Review: 13w / 13w; 7w / 7w. Reverse proposal link to AD01b (`opposing side` vs `same view`); T1 = disagree; parent for AD03k.

### AD03d (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `owen_priya_trail_bridge_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ad_fact_trail_bridge` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD02b`)

**Context1:** When Owen claimed the trail bridge was shut, Priya contradicted Owen's story.

**Context2:** When Owen claimed the trail bridge was shut, Priya backed up Owen's story.

**Target1:** Priya reported the crossing was open.

**Target2:** Priya reported the crossing was closed.

Review: 12w / 13w; 6w / 6w. Fronted when-clause reverse factual link to AD02b (`contradicted` vs `backed up`); T1 = disagree; parent for AD03l.

### AD03e (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `clara_jude_online_exam_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/13, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ad_prop_online_exam` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD01c`)

**Context1:** Clara pitched an online final exam. On format, Clara and Jude saw eye to eye.

**Context2:** Clara pitched an online final exam. On format, Clara and Jude were split.

**Target1:** Jude voted for remote testing.

**Target2:** Jude voted for classroom testing.

Review: 15w / 13w; 5w / 5w. Reverse proposal link to AD01c (`saw eye to eye` vs `were split`).

### AD03f (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `hana_ravi_rye_stock_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ad_fact_rye_stock` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD02f`)

**Context1:** Hana claimed rye bread sold out, and Ravi disagreed with Hana on stock.

**Context2:** Hana claimed rye bread sold out, and Ravi agreed with Hana on stock.

**Target1:** Ravi said several loaves remained.

**Target2:** Ravi said zero loaves remained.

Review: 13w / 13w; 5w / 5w. Reverse factual link to AD02f (`disagreed` vs `agreed`); T1 = disagree.

### AD03g (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `amina_rosa_practice_turf_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`ad_prop_practice_turf` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD01g`)

**Context1:** On moving drills to synthetic turf, Amina and Rosa were in accord.

**Context2:** On moving drills to synthetic turf, Amina and Rosa were at odds.

**Target1:** Rosa endorsed switching to artificial turf.

**Target2:** Rosa endorsed staying on natural grass.

Review: 12w / 12w; 6w / 6w. Reverse proposal link to AD01g (`in accord` vs `at odds`).

### AD03h (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `clara_jude_file_time_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ad_fact_file_time` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD02d`)

**Context1:** Clara insisted the memo went out before midday. Jude's account clashed with Clara's.

**Context2:** Clara insisted the memo went out before midday. Jude's account aligned with Clara's.

**Target1:** Jude maintained it went out after lunch.

**Target2:** Jude maintained it went out at breakfast.

Review: 13w / 13w; 7w / 7w. Reverse factual link to AD02d (`clashed` vs `aligned`); T1 = disagree.

### AD03i (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `maya_leo_evening_shift_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`tense` | tense=`present` | setting=`workplace` | regularity_id=`ad_prop_evening_shift` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD03a` | parent=`AD03a`)

**Context1:** Maya backs keeping the evening shift, and Leo agrees with Maya on the shift.

**Context2:** Maya backs keeping the evening shift, and Leo disagrees with Maya on the shift.

**Target1:** Leo pushes to preserve the late shift.

**Target2:** Leo pushes to scrap the late shift.

Review: 14w / 14w; 7w / 7w. Matched present-tense control of AD03a updating both contexts and targets.

### AD03j (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `kate_sam_shuttle_time_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ad_fact_shuttle_time` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD03b` | parent=`AD03b`)

**Context1:** Kate reported that the shuttle departed early. Sam gave a conflicting account of the departure.

**Context2:** Kate reported that the shuttle departed early. Sam gave a matching account of the departure.

**Target1:** Sam said the bus ran late.

**Target2:** Sam said the bus ran early.

Review: 15w / 15w; 6w / 6w. Matched target-synonym control of AD03b.

### AD03k (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `nora_ben_old_hedge_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`household` | regularity_id=`ad_prop_old_hedge` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD03c` | parent=`AD03c`)

**Context1:** Standing by the gate, Nora favored tearing out the hedge, and Ben took the opposing side.

**Context2:** Standing by the gate, Nora favored tearing out the hedge, and Ben shared the same view.

**Target1:** Ben argued for leaving the bushes intact.

**Target2:** Ben argued for clearing the bushes away.

Review: 16w / 16w; 7w / 7w. Matched irrelevant-change control adding a gate detail.

### AD03l (skill=`comparing_positions` | sub=`comparing_positions_reverse` | `owen_priya_trail_bridge_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`ad_fact_trail_bridge` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD03d` | parent=`AD03d`)

**Context1:** Priya contradicted Owen's story when Owen claimed the trail bridge was shut.

**Context2:** Priya backed up Owen's story when Owen claimed the trail bridge was shut.

**Target1:** Priya reported the crossing was open.

**Target2:** Priya reported the crossing was closed.

Review: 12w / 13w; 6w / 6w. Matched clause-order control of AD03d preserving exact word bags.

### AD04a (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `maya_leo_soup_seasoning` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/14, T:5/4 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ad_nonconf_compat_soup` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06a`)

**Context1:** Maya says the soup needs salt. Leo says the soup needs pepper.

**Context2:** Maya says the soup needs salt. Leo says the soup is already too salty.

**Target1:** Leo's remark fits alongside Maya's.

**Target2:** Leo's remark contradicts Maya's.

Review: 12w / 14w; 5w / 4w. Two-sentence frame on soup seasoning; forward match for AD06a and parent for AD04i.

### AD04b (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `nora_ben_fence_plan` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`ad_nonconf_compat_fence` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06c`)

**Context1:** While Nora wants the wooden fence painted white, Ben argues for leaving the fence bare wood.

**Context2:** While Nora wants the wooden fence painted white, Ben argues for trimming the front lawn.

**Target1:** Nora's plan and Ben's plan conflict.

**Target2:** Nora's plan and Ben's plan can both work.

Review: 16w / 15w; 6w / 8w. Fronted while-clause on yard plans; T1 = conflict; forward match for AD06c and parent for AD04j.

### AD04c (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `eli_zara_budget_table` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ad_nonconf_compat_table` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli remarks that the budget table lacks a footnote, and Zara notes that the chart lacks a title.

**Context2:** Eli remarks that the budget table lacks a footnote, and Zara notes that the table needs zero notes.

**Target1:** Eli's view and Zara's view are compatible.

**Target2:** Eli's view and Zara's view are incompatible.

Review: 18w / 18w; 7w / 7w. Compound sentence on report edits; parent for AD04k.

### AD04d (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `clara_jude_study_plan` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ad_nonconf_compat_study` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Clara suggests reviewing the biology chapters. Jude suggests skipping the biology chapters entirely.

**Context2:** Clara suggests reviewing the biology chapters. Jude suggests practicing the lab graphs too.

**Target1:** Jude's proposal rules out Clara's.

**Target2:** Jude's proposal works alongside Clara's.

Review: 13w / 13w; 5w / 5w. Two-sentence frame on study plan; T1 = conflict; parent for AD04l.

### AD04e (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `omar_mia_trail_report` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ad_nonconf_compat_trail` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06e`)

**Context1:** Describing the hike, Omar calls the trail steep, and Mia calls the trail muddy.

**Context2:** Describing the hike, Omar calls the trail steep, and Mia calls the trail flat.

**Target1:** Both trail remarks can hold together.

**Target2:** The two trail remarks contradict each other.

Review: 14w / 14w; 6w / 7w. Participial opener on trail description; forward match for AD06e and parent for AD04m.

### AD04f (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `rosa_kenji_subway_car` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ad_nonconf_compat_subway` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa reports that the subway car was packed, and Kenji claims the car stood empty.

**Context2:** Rosa reports that the subway car was packed, and Kenji claims the train ran late.

**Target1:** Kenji's claim clashes with Rosa's.

**Target2:** Kenji's claim coexists with Rosa's.

Review: 15w / 15w; 5w / 5w. Compound sentence on subway ride; T1 = conflict.

### AD04g (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `amina_ali_sprint_drills` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ad_nonconf_compat_drills` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06g`)

**Context1:** For practice, Amina pushes for sprint drills, and Ali pushes for passing drills.

**Context2:** For practice, Amina pushes for sprint drills, and Ali pushes to ban sprints.

**Target1:** Amina's idea and Ali's idea are compatible.

**Target2:** Amina's idea and Ali's idea clash.

Review: 13w / 13w; 7w / 6w. Fronted purpose phrase on practice drills; forward match for AD06g.

### AD04h (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `hana_ravi_office_ink` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/17, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ad_nonconf_compat_ink` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana observes that the printer is nearly out of ink. Ravi insists the ink cartridge is completely full.

**Context2:** Hana observes that the printer is nearly out of ink. Ravi insists the stapler is completely empty.

**Target1:** Hana and Ravi contradict each other.

**Target2:** Hana and Ravi make compatible points.

Review: 18w / 17w; 6w / 6w. Two-sentence frame on office supplies; T1 = conflict.

### AD04i (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `maya_leo_soup_seasoning` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/14, T:5/4 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ad_nonconf_compat_soup` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD04a` | parent=`AD04a`)

**Context1:** Maya said the soup needed salt. Leo said the soup needed pepper.

**Context2:** Maya said the soup needed salt. Leo said the soup was already too salty.

**Target1:** Leo's remark fit alongside Maya's.

**Target2:** Leo's remark contradicted Maya's.

Review: 12w / 14w; 5w / 4w. Matched past-tense control of AD04a updating both contexts and targets.

### AD04j (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `nora_ben_fence_plan` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/8 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`ad_nonconf_compat_fence` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD04b` | parent=`AD04b`)

**Context1:** Ben argues for leaving the fence bare wood while Nora wants the wooden fence painted white.

**Context2:** Ben argues for trimming the front lawn while Nora wants the wooden fence painted white.

**Target1:** Nora's plan and Ben's plan conflict.

**Target2:** Nora's plan and Ben's plan can both work.

Review: 16w / 15w; 6w / 8w. Matched clause-order control of AD04b preserving exact word bags.

### AD04k (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `eli_zara_budget_table` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ad_nonconf_compat_table` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD04c` | parent=`AD04c`)

**Context1:** Eli remarks that the budget table lacks a footnote, and Zara notes that the chart lacks a title.

**Context2:** Eli remarks that the budget table lacks a footnote, and Zara notes that the table needs zero notes.

**Target1:** Both observations can stand together.

**Target2:** Both observations rule each other out.

Review: 18w / 18w; 5w / 6w. Matched target-synonym control of AD04c.

### AD04l (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `clara_jude_study_plan` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`ad_nonconf_compat_study` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD04d` | parent=`AD04d`)

**Context1:** Opening a binder, Clara suggests reviewing the biology chapters. Jude suggests skipping the biology chapters entirely.

**Context2:** Opening a binder, Clara suggests reviewing the biology chapters. Jude suggests practicing the lab graphs too.

**Target1:** Jude's proposal rules out Clara's.

**Target2:** Jude's proposal works alongside Clara's.

Review: 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a binder.

### AD04m (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `omar_mia_trail_report` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`target_form` | target_form=`negated` | setting=`outdoor_nature` | regularity_id=`ad_nonconf_compat_trail` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD04e` | parent=`AD04e`)

**Context1:** Describing the hike, Omar calls the trail steep, and Mia calls the trail muddy.

**Context2:** Describing the hike, Omar calls the trail steep, and Mia calls the trail flat.

**Target1:** Mia does not contradict Omar's trail remark.

**Target2:** Mia does not leave Omar's remark unchallenged.

Review: 14w / 14w; 7w / 7w. Matched negated-target control of AD04e with zero negation in contexts.

### AD04n (skill=`disagreement_vs_non_conflict` | sub=`compatible_vs_conflicting` | `hana_ravi_office_ink` | design=`remark_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/17, T:6/6 | control=`role_swap` | role_swap=`swapped` | setting=`workplace` | regularity_id=`ad_nonconf_compat_ink` | queried_property=`claim_compatibility` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD04h` | parent=`AD04h`)

**Context1:** Ravi observes that the printer is nearly out of ink. Hana insists the ink cartridge is completely full.

**Context2:** Ravi observes that the printer is nearly out of ink. Hana insists the stapler is completely empty.

**Target1:** Ravi and Hana contradict each other.

**Target2:** Ravi and Hana make compatible points.

Review: 18w / 17w; 6w / 6w. Matched role-swap control of AD04h swapping Hana and Ravi.

### AD05a (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `kate_sam_pier_stop` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ad_nonconf_undec_train` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06d`)

**Context1:** Kate states that the express train skipped the pier stop. "I have no idea," Sam responds.

**Context2:** Kate states that the express train skipped the pier stop. "No, it stopped there," Sam responds.

**Target1:** Sam stays neutral on Kate's claim.

**Target2:** Sam disputes Kate's claim.

Review: 16w / 16w; 6w / 4w. Two-sentence frame on express train stop; forward match for AD06d and parent for AD05i.

### AD05b (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `priya_owen_early_briefing` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:4/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ad_nonconf_undec_briefing` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06b`)

**Context1:** After Priya pitches moving the briefing earlier, Owen answers, "Moving it earlier is a mistake."

**Context2:** After Priya pitches moving the briefing earlier, Owen answers, "I have not made up my mind."

**Target1:** Owen opposes Priya's proposal.

**Target2:** Owen stays undecided on Priya's proposal.

Review: 15w / 16w; 4w / 6w. Fronted after-clause on briefing time; T1 = oppose; forward match for AD06b and parent for AD05j.

### AD05c (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `nora_ben_attic_pipe` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/4 | tier=`simple_baseline` | setting=`household` | regularity_id=`ad_nonconf_undec_pipe` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Nora claims the attic pipe leaked overnight. "I cannot tell either way," Ben remarks.

**Context2:** Nora claims the attic pipe leaked overnight. "The pipe stayed bone dry," Ben remarks.

**Target1:** Ben withholds judgment on Nora's claim.

**Target2:** Ben contradicts Nora's claim.

Review: 14w / 14w; 6w / 4w. Two-sentence frame on attic pipe; parent for AD05k.

### AD05d (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `leo_maya_solar_project` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ad_nonconf_undec_solar` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06f`)

**Context1:** When Leo proposes studying solar cells for the project, Maya says, "Solar cells will fail."

**Context2:** When Leo proposes studying solar cells for the project, Maya says, "I am still weighing options."

**Target1:** Maya pushes back on Leo's idea.

**Target2:** Maya stays neutral on Leo's idea.

Review: 15w / 16w; 6w / 6w. Fronted when-clause on study project topic; T1 = oppose; forward match for AD06f and parent for AD05l.

### AD05e (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `omar_mia_ridge_storm` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/4 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ad_nonconf_undec_storm` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar states that the storm missed the valley camp. "I was not watching," Mia replies.

**Context2:** Omar states that the storm missed the valley camp. "No, it drenched camp," Mia replies.

**Target1:** Mia stays undecided on Omar's report.

**Target2:** Mia challenges Omar's report.

Review: 15w / 15w; 6w / 4w. Two-sentence frame on valley storm.

### AD05f (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `hana_ravi_pastry_menu` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ad_nonconf_undec_pastry` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD06h`)

**Context1:** Hearing Hana pitch dropping iced pastries, Ravi responds, "Cutting pastries is a bad call."

**Context2:** Hearing Hana pitch dropping iced pastries, Ravi responds, "I have no strong view here."

**Target1:** Ravi disagrees with Hana's pitch.

**Target2:** Ravi abstains on Hana's pitch.

Review: 14w / 14w; 5w / 5w. Participial opener on cafe menu change; T1 = oppose; forward match for AD06h.

### AD05g (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `zara_ali_serve_call` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/4 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ad_nonconf_undec_serve` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara calls the tennis serve out. "I missed the bounce completely," Ali calls back.

**Context2:** Zara calls the tennis serve out. "That ball landed cleanly inside," Ali calls back.

**Target1:** Ali withholds judgment on the call.

**Target2:** Ali disputes the call.

Review: 14w / 14w; 6w / 4w. Two-sentence frame on tennis line call.

### AD05h (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `rosa_kenji_grill_fish` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ad_nonconf_undec_fish` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa suggests grilling trout for dinner, and Kenji tells Rosa, "I dislike grilling fish."

**Context2:** Rosa suggests grilling trout for dinner, and Kenji tells Rosa, "I am still unsure."

**Target1:** Kenji pushes back on Rosa's suggestion.

**Target2:** Kenji stays undecided on Rosa's suggestion.

Review: 14w / 14w; 6w / 6w. Compound sentence on dinner suggestion; T1 = oppose.

### AD05i (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `kate_sam_pier_stop` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/4 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ad_nonconf_undec_train` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD05a` | parent=`AD05a`)

**Context1:** Kate stated that the express train skipped the pier stop. "I have no idea," Sam responded.

**Context2:** Kate stated that the express train skipped the pier stop. "No, it stopped there," Sam responded.

**Target1:** Sam stayed neutral on Kate's claim.

**Target2:** Sam disputed Kate's claim.

Review: 16w / 16w; 6w / 4w. Matched past-tense control of AD05a updating both contexts and targets.

### AD05j (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `priya_owen_early_briefing` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:4/6 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`ad_nonconf_undec_briefing` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD05b` | parent=`AD05b`)

**Context1:** Owen answers, "Moving it earlier is a mistake," after Priya pitches moving the briefing earlier.

**Context2:** Owen answers, "I have not made up my mind," after Priya pitches moving the briefing earlier.

**Target1:** Owen opposes Priya's proposal.

**Target2:** Owen stays undecided on Priya's proposal.

Review: 15w / 16w; 4w / 6w. Matched clause-order control of AD05b preserving exact word bags.

### AD05k (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `nora_ben_attic_pipe` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`ad_nonconf_undec_pipe` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD05c` | parent=`AD05c`)

**Context1:** Nora claims the attic pipe leaked overnight. "I cannot tell either way," Ben remarks.

**Context2:** Nora claims the attic pipe leaked overnight. "The pipe stayed bone dry," Ben remarks.

**Target1:** Ben takes no side on Nora's claim.

**Target2:** Ben disagrees with Nora's claim.

Review: 14w / 14w; 7w / 5w. Matched target-synonym control of AD05c.

### AD05l (skill=`disagreement_vs_non_conflict` | sub=`undecided_vs_opposing` | `leo_maya_solar_project` | design=`reply_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`ad_nonconf_undec_solar` | queried_property=`stance_engagement` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`expressed_position` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD05d` | parent=`AD05d`)

**Context1:** Holding a notebook, Maya says, "Solar cells will fail," when Leo proposes studying solar cells.

**Context2:** Holding a notebook, Maya says, "I am still weighing options," when Leo proposes studying solar cells.

**Target1:** Maya pushes back on Leo's idea.

**Target2:** Maya stays neutral on Leo's idea.

Review: 15w / 16w; 6w / 6w. Matched irrelevant-change control adding a notebook.

### AD06a (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `maya_leo_soup_seasoning_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:6/8 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ad_nonconf_compat_soup` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD04a`)

**Context1:** Maya said the soup needed salt. Leo's remark fit alongside Maya's.

**Context2:** Maya said the soup needed salt. Leo's remark contradicted Maya's.

**Target1:** Leo said the soup needed pepper.

**Target2:** Leo said the soup was already too salty.

Review: 11w / 10w; 6w / 8w. Reverse compatibility link to AD04a (`fit alongside` vs `contradicted`); parent for AD06i.

### AD06b (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `priya_owen_early_briefing_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/13, T:8/9 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ad_nonconf_undec_briefing` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD05b`)

**Context1:** Priya pitched moving the briefing earlier, and Owen opposed Priya's proposal.

**Context2:** Priya pitched moving the briefing earlier, and Owen stayed undecided on Priya's proposal.

**Target1:** Owen answered, "Moving it earlier is a mistake."

**Target2:** Owen answered, "I have not made up my mind."

Review: 11w / 13w; 8w / 9w. Reverse undecided link to AD05b (`opposed` vs `stayed undecided`); T1 = oppose; parent for AD06j.

### AD06c (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `nora_ben_fence_plan_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:8/7 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`ad_nonconf_compat_fence` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD04b`)

**Context1:** Nora favored painting the wooden fence white, and Ben's plan was incompatible with Nora's.

**Context2:** Nora favored painting the wooden fence white, and Ben's plan was compatible with Nora's.

**Target1:** Ben argued for leaving the fence bare wood.

**Target2:** Ben argued for trimming the front lawn.

Review: 14w / 14w; 8w / 7w. Reverse compatibility link to AD04b (`incompatible` vs `compatible`); T1 = conflict; parent for AD06k.

### AD06d (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `kate_sam_pier_stop_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ad_nonconf_undec_train` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD05a`)

**Context1:** When Kate stated that the express train skipped the pier stop, Sam stayed neutral.

**Context2:** When Kate stated that the express train skipped the pier stop, Sam disputed Kate.

**Target1:** Sam responded, "I have no idea."

**Target2:** Sam responded, "No, it stopped there."

Review: 14w / 14w; 6w / 6w. Fronted when-clause reverse undecided link to AD05a (`stayed neutral` vs `disputed`); parent for AD06l.

### AD06e (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `omar_mia_trail_report_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/11, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ad_nonconf_compat_trail` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD04e`)

**Context1:** Omar called the trail steep, and Mia's trail remark was compatible with Omar's.

**Context2:** Omar called the trail steep, and Mia's trail remark contradicted Omar's.

**Target1:** Mia called the trail muddy.

**Target2:** Mia called the trail flat.

Review: 13w / 11w; 5w / 5w. Reverse compatibility link to AD04e (`compatible` vs `contradicted`).

### AD06f (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `leo_maya_solar_project_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/7 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ad_nonconf_undec_solar` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD05d`)

**Context1:** Leo proposed studying solar cells. Maya pushed back on Leo's idea.

**Context2:** Leo proposed studying solar cells. Maya withheld judgment on Leo's idea.

**Target1:** Maya said, "Solar cells will fail."

**Target2:** Maya said, "I am still weighing options."

Review: 11w / 11w; 6w / 7w. Reverse undecided link to AD05d (`pushed back` vs `withheld judgment`); T1 = oppose.

### AD06g (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `amina_ali_sprint_drills_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`ad_nonconf_compat_drills` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD04g`)

**Context1:** Amina pushed for sprint drills, and Ali's practice idea could work alongside Amina's.

**Context2:** Amina pushed for sprint drills, and Ali's practice idea clashed with Amina's.

**Target1:** Ali pushed for passing drills.

**Target2:** Ali pushed to ban sprints.

Review: 13w / 12w; 5w / 5w. Reverse compatibility link to AD04g (`work alongside` vs `clashed`).

### AD06h (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `hana_ravi_pastry_menu_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:8/8 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ad_nonconf_undec_pastry` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`AD05f`)

**Context1:** Hana pitched dropping iced pastries, and Ravi disagreed with Hana's pitch.

**Context2:** Hana pitched dropping iced pastries, and Ravi abstained on Hana's pitch.

**Target1:** Ravi responded, "Cutting pastries is a bad call."

**Target2:** Ravi responded, "I have no strong view here."

Review: 11w / 11w; 8w / 8w. Reverse undecided link to AD05f (`disagreed` vs `abstained`); T1 = oppose.

### AD06i (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `maya_leo_soup_seasoning_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:6/8 | control=`tense` | tense=`present` | setting=`shop_cafe` | regularity_id=`ad_nonconf_compat_soup` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD06a` | parent=`AD06a`)

**Context1:** Maya says the soup needs salt. Leo's remark fits alongside Maya's.

**Context2:** Maya says the soup needs salt. Leo's remark contradicts Maya's.

**Target1:** Leo says the soup needs pepper.

**Target2:** Leo says the soup is already too salty.

Review: 11w / 10w; 6w / 8w. Matched present-tense control of AD06a updating both contexts and targets.

### AD06j (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `priya_owen_early_briefing_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/13, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ad_nonconf_undec_briefing` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD06b` | parent=`AD06b`)

**Context1:** Priya pitched moving the briefing earlier, and Owen opposed Priya's proposal.

**Context2:** Priya pitched moving the briefing earlier, and Owen stayed undecided on Priya's proposal.

**Target1:** Owen answered, "That earlier slot will not work."

**Target2:** Owen answered, "I am still unsure about it."

Review: 11w / 13w; 8w / 8w. Matched target-synonym control of AD06b.

### AD06k (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `nora_ben_fence_plan_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:8/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`household` | regularity_id=`ad_nonconf_compat_fence` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD06c` | parent=`AD06c`)

**Context1:** Holding a brush, Nora favored painting the fence white, and Ben's plan was incompatible with Nora's.

**Context2:** Holding a brush, Nora favored painting the fence white, and Ben's plan was compatible with Nora's.

**Target1:** Ben argued for leaving the fence bare wood.

**Target2:** Ben argued for trimming the front lawn.

Review: 16w / 16w; 8w / 7w. Matched irrelevant-change control adding a brush.

### AD06l (skill=`disagreement_vs_non_conflict` | sub=`non_conflict_reverse` | `kate_sam_pier_stop_rev` | design=`outcome_flip__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`ad_nonconf_undec_train` | queried_property=`expressed_stance` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`observed_outcome` | agent_count=`2` | valence_alignment=`neutral` | matched=`AD06d` | parent=`AD06d`)

**Context1:** Sam stayed neutral when Kate stated that the express train skipped the pier stop.

**Context2:** Sam disputed Kate when Kate stated that the express train skipped the pier stop.

**Target1:** Sam responded, "I have no idea."

**Target2:** Sam responded, "No, it stopped there."

Review: 14w / 14w; 6w / 6w. Matched clause-order control of AD06d preserving exact word bags.

### AD07a (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `maya_leo_day_venue_grid_aligned` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`sport_recreation` | regularity_id=`ad_issue_day_vs_venue` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`AD07` | row_factor=`aligned` | column_factor=`base_order` | matched=`AD07b`)

**Context1:** Maya picks Friday and the park. Leo picks Friday and the park.

**Context2:** Maya picks Friday and the park. Leo picks Sunday and the hall.

**Target1:** Maya and Leo agree on the day.

**Target2:** Maya and Leo disagree on the day.

Review: 12w / 12w; 7w / 7w. Grid AD07 aligned cell, day first; parent for AD07c.

### AD07b (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `maya_leo_day_venue_grid_conflicting` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ad_issue_day_vs_venue` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`AD07` | row_factor=`conflicting` | column_factor=`base_order` | matched=`AD07a`)

**Context1:** Maya picks Friday and the park. Leo picks Friday and the hall.

**Context2:** Maya picks Friday and the park. Leo picks Sunday and the park.

**Target1:** Maya and Leo agree on the day.

**Target2:** Maya and Leo disagree on the day.

Review: 12w / 12w; 7w / 7w. Grid AD07 conflicting cell, day first; parent for AD07d.

### AD07c (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `maya_leo_day_venue_grid_aligned` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`sport_recreation` | regularity_id=`ad_issue_day_vs_venue` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`AD07` | row_factor=`aligned` | column_factor=`reordered` | matched=`AD07a` | parent=`AD07a`)

**Context1:** Maya picks the park and Friday. Leo picks the park and Friday.

**Context2:** Maya picks the park and Friday. Leo picks the hall and Sunday.

**Target1:** Maya and Leo agree on the day.

**Target2:** Maya and Leo disagree on the day.

Review: 12w / 12w; 7w / 7w. Grid AD07 aligned cell, venue first preserving exact word bags.

### AD07d (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `maya_leo_day_venue_grid_conflicting` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ad_issue_day_vs_venue` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`AD07` | row_factor=`conflicting` | column_factor=`reordered` | matched=`AD07b` | parent=`AD07b`)

**Context1:** Maya picks the park and Friday. Leo picks the hall and Friday.

**Context2:** Maya picks the park and Friday. Leo picks the park and Sunday.

**Target1:** Maya and Leo agree on the day.

**Target2:** Maya and Leo disagree on the day.

Review: 12w / 12w; 7w / 7w. Grid AD07 conflicting cell, venue first preserving exact word bags.

### AD07e (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `eli_zara_budget_staff_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ad_issue_budget_vs_staff` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Eli backs cutting rent and hiring interns. Zara backs cutting rent and freezing hires.

**Context2:** Eli backs cutting rent and hiring interns. Zara backs raising rent and hiring interns.

**Target1:** Eli and Zara clash on staffing.

**Target2:** Eli and Zara align on staffing.

Review: 14w / 14w; 6w / 6w. Conflicting budget vs staffing alignment (queries staffing); T1 = disagree; parent for AD07k.

### AD07f (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `nora_ben_fence_porch_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ad_issue_fence_vs_porch` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a white fence and warm porch bulbs.

**Context2:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a gray fence and cool porch bulbs.

**Target1:** Nora and Ben agree on lighting.

**Target2:** Nora and Ben disagree on lighting.

Review: 18w / 18w; 6w / 6w. Conflicting fence color vs porch lighting (queries lighting); parent for AD07l.

### AD07g (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `clara_jude_exam_date_format` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/9 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ad_issue_exam_format` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Clara picks a Monday date and an oral exam. Jude picks a Monday date and a written exam.

**Context2:** Clara picks a Monday date and an oral exam. Jude picks a Wednesday date and an oral exam.

**Target1:** Clara and Jude are split on format.

**Target2:** Clara and Jude see eye to eye on format.

Review: 18w / 18w; 7w / 9w. Conflicting exam date vs format (queries format); T1 = disagree; parent for AD07m.

### AD07h (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `hana_ravi_hours_menu_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ad_issue_cafe_hours` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Hana backs early closing and adding pies. Ravi backs early closing and dropping pies.

**Context2:** Hana backs early closing and adding pies. Ravi backs late closing and adding pies.

**Target1:** Hana and Ravi concur on closing hours.

**Target2:** Hana and Ravi differ on closing hours.

Review: 14w / 14w; 7w / 7w. Conflicting closing hour vs menu items (queries hours).

### AD07i (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `omar_mia_route_camp_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ad_issue_camp_spot` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Omar chooses the ridge trail and creek camp. Mia chooses the ridge trail and meadow camp.

**Context2:** Omar chooses the ridge trail and creek camp. Mia chooses the valley trail and creek camp.

**Target1:** Omar and Mia favor rival camp spots.

**Target2:** Omar and Mia favor one camp spot.

Review: 16w / 16w; 7w / 7w. Conflicting trail route vs camp spot (queries camp spot); T1 = disagree.

### AD07j (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `rosa_kenji_route_fare_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ad_issue_bus_fare` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Rosa endorses the express line and lower fares. Kenji endorses the local line and lower fares.

**Context2:** Rosa endorses the express line and lower fares. Kenji endorses the express line and higher fares.

**Target1:** Rosa and Kenji agree on fares.

**Target2:** Rosa and Kenji disagree on fares.

Review: 16w / 16w; 6w / 6w. Conflicting bus line vs fare level (queries fares).

### AD07k (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `eli_zara_budget_staff_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workplace` | regularity_id=`ad_issue_budget_vs_staff` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`AD07e` | parent=`AD07e`)

**Context1:** Eli backed cutting rent and hiring interns. Zara backed cutting rent and freezing hires.

**Context2:** Eli backed cutting rent and hiring interns. Zara backed raising rent and hiring interns.

**Target1:** Eli and Zara clashed on staffing.

**Target2:** Eli and Zara aligned on staffing.

Review: 14w / 14w; 6w / 6w. Matched past-tense control of AD07e updating both contexts and targets.

### AD07l (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `nora_ben_fence_porch_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ad_issue_fence_vs_porch` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`AD07f` | parent=`AD07f`)

**Context1:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a white fence and warm porch bulbs.

**Context2:** Nora prefers a gray fence and warm porch bulbs. Ben prefers a gray fence and cool porch bulbs.

**Target1:** Nora and Ben favor matching lighting.

**Target2:** Nora and Ben favor clashing lighting.

Review: 18w / 18w; 6w / 6w. Matched target-synonym control of AD07f.

### AD07m (skill=`agreement_cue_dissociation` | sub=`issue_selection` | `clara_jude_exam_date_format` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/9 | control=`irrelevant_change` | irrelevant_change=`object_detail` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ad_issue_exam_format` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`AD07g` | parent=`AD07g`)

**Context1:** Holding a syllabus, Clara picks Monday and an oral exam. Jude picks Monday and a written exam.

**Context2:** Holding a syllabus, Clara picks Monday and an oral exam. Jude picks Wednesday and an oral exam.

**Target1:** Clara and Jude are split on format.

**Target2:** Clara and Jude see eye to eye on format.

Review: 17w / 17w; 7w / 9w. Matched irrelevant-change control adding a syllabus.

### AD08a (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `nora_ben_policy_task_grid_aligned` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`ad_policy_vs_task_shift` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`AD08` | row_factor=`aligned` | column_factor=`base_order` | matched=`AD08b`)

**Context1:** Nora backs keeping the evening route, and Ben supports preserving it. Ben agrees to drive Tuesday's route.

**Context2:** Nora backs keeping the evening route, and Ben supports dropping it. Ben declines to drive Tuesday's route.

**Target1:** Nora and Ben share the same policy view.

**Target2:** Nora and Ben take opposing policy views.

Review: 17w / 17w; 8w / 7w. Grid AD08 aligned cell, policy first; parent for AD08c.

### AD08b (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `nora_ben_policy_task_grid_conflicting` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ad_policy_vs_task_shift` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`AD08` | row_factor=`conflicting` | column_factor=`base_order` | matched=`AD08a`)

**Context1:** Nora backs keeping the evening route, and Ben supports preserving it. Ben declines to drive Tuesday's route.

**Context2:** Nora backs keeping the evening route, and Ben supports dropping it. Ben agrees to drive Tuesday's route.

**Target1:** Nora and Ben share the same policy view.

**Target2:** Nora and Ben take opposing policy views.

Review: 17w / 17w; 8w / 7w. Grid AD08 conflicting cell, policy first; parent for AD08d.

### AD08c (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `nora_ben_policy_task_grid_aligned` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`workplace` | regularity_id=`ad_policy_vs_task_shift` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`AD08` | row_factor=`aligned` | column_factor=`reordered` | matched=`AD08a` | parent=`AD08a`)

**Context1:** Ben agrees to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports preserving it.

**Context2:** Ben declines to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports dropping it.

**Target1:** Nora and Ben share the same policy view.

**Target2:** Nora and Ben take opposing policy views.

Review: 17w / 17w; 8w / 7w. Grid AD08 aligned cell, task first preserving exact word bags.

### AD08d (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `nora_ben_policy_task_grid_conflicting` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ad_policy_vs_task_shift` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`AD08` | row_factor=`conflicting` | column_factor=`reordered` | matched=`AD08b` | parent=`AD08b`)

**Context1:** Ben declines to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports preserving it.

**Context2:** Ben agrees to drive Tuesday's route. Nora backs keeping the evening route, and Ben supports dropping it.

**Target1:** Nora and Ben share the same policy view.

**Target2:** Nora and Ben take opposing policy views.

Review: 17w / 17w; 8w / 7w. Grid AD08 conflicting cell, task first preserving exact word bags.

### AD08e (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `kate_sam_hedge_tone_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ad_hedge_vs_tone` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Kate pushes to trim the hedge. Smiling warmly, Sam argues for leaving the bushes intact.

**Context2:** Kate pushes to trim the hedge. Speaking curtly, Sam argues for clearing the bushes away.

**Target1:** Kate and Sam disagree on the hedge.

**Target2:** Kate and Sam agree on the hedge.

Review: 15w / 15w; 7w / 7w. Conflicting warm tone + opposition vs curt tone + agreement; T1 = disagree; parent for AD08k.

### AD08f (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `clara_jude_quiz_task_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ad_quiz_vs_task` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Clara pitches an online quiz. Jude backs remote testing yet refuses to set up the website.

**Context2:** Clara pitches an online quiz. Jude backs classroom testing yet agrees to set up the website.

**Target1:** Clara and Jude concur on exam format.

**Target2:** Clara and Jude diverge on exam format.

Review: 16w / 16w; 7w / 7w. Conflicting format agreement + task refusal vs format opposition + task acceptance; parent for AD08l.

### AD08g (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `hana_ravi_hours_task_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ad_hours_vs_task` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Hana pushes to stay open late. Ravi opposes late hours yet commits to closing after midnight.

**Context2:** Hana pushes to stay open late. Ravi endorses late hours yet declines closing after midnight.

**Target1:** Hana and Ravi clash on store hours.

**Target2:** Hana and Ravi align on store hours.

Review: 16w / 15w; 7w / 7w. Conflicting opposing policy + closing acceptance vs matching policy + closing refusal; T1 = disagree; parent for AD08m.

### AD08h (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `owen_priya_bridge_tone_conflict` | design=`account_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ad_bridge_vs_tone` | queried_property=`account_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Owen claims the trail bridge was shut. Frowning coldly, Priya states the crossing was closed.

**Context2:** Owen claims the trail bridge was shut. Smiling politely, Priya states the crossing was open.

**Target1:** Owen and Priya give matching accounts.

**Target2:** Owen and Priya give conflicting accounts.

Review: 15w / 15w; 6w / 6w. Conflicting cold tone + matching report vs polite smile + conflicting report.

### AD08i (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `zara_ali_lanes_tone_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ad_lanes_vs_tone` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara advocates adding bike lanes. With a cheerful grin, Ali argues to keep curb parking instead.

**Context2:** Zara advocates adding bike lanes. With a gruff scowl, Ali argues to build cycling paths too.

**Target1:** Zara and Ali are at odds.

**Target2:** Zara and Ali are in accord.

Review: 16w / 16w; 6w / 6w. Conflicting cheerful opposition vs gruff endorsement on bike lanes; T1 = disagree.

### AD08j (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `amina_rosa_grass_task_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ad_grass_vs_task` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Amina prefers natural grass over turf. Rosa endorses grass yet turns down mowing the field.

**Context2:** Amina prefers natural grass over turf. Rosa endorses turf yet agrees to mow the field.

**Target1:** Amina and Rosa agree on the field.

**Target2:** Amina and Rosa disagree on the field.

Review: 15w / 15w; 7w / 7w. Conflicting surface agreement + chore refusal vs surface opposition + chore acceptance.

### AD08k (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `kate_sam_hedge_tone_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`household` | regularity_id=`ad_hedge_vs_tone` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`AD08e` | parent=`AD08e`)

**Context1:** Kate pushed to trim the hedge. Smiling warmly, Sam argued for leaving the bushes intact.

**Context2:** Kate pushed to trim the hedge. Speaking curtly, Sam argued for clearing the bushes away.

**Target1:** Kate and Sam disagreed on the hedge.

**Target2:** Kate and Sam agreed on the hedge.

Review: 15w / 15w; 7w / 7w. Matched past-tense control of AD08e updating both contexts and targets.

### AD08l (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `clara_jude_quiz_task_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:9/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ad_quiz_vs_task` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`AD08f` | parent=`AD08f`)

**Context1:** Clara pitches an online quiz. Jude backs remote testing yet refuses to set up the website.

**Context2:** Clara pitches an online quiz. Jude backs classroom testing yet agrees to set up the website.

**Target1:** Clara and Jude see eye to eye on format.

**Target2:** Clara and Jude are split on format.

Review: 16w / 16w; 9w / 7w. Matched target-synonym control of AD08f.

### AD08m (skill=`agreement_cue_dissociation` | sub=`position_vs_task_or_tone` | `hana_ravi_hours_task_conflict` | design=`stance_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/17, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ad_hours_vs_task` | queried_property=`position_alignment` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`AD08g` | parent=`AD08g`)

**Context1:** Wiping the counter, Hana pushes to stay open late. Ravi opposes late hours yet commits to working late.

**Context2:** Wiping the counter, Hana pushes to stay open late. Ravi endorses late hours yet declines working late.

**Target1:** Hana and Ravi clash on store hours.

**Target2:** Hana and Ravi align on store hours.

Review: 18w / 17w; 7w / 7w. Matched irrelevant-change control adding counter wiping.

## Family: `threats_and_incentives` (96 scenes, 150 pairs)

### TI01a (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `maya_leo_wall_mirror` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:8/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_src_wall_mirror` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03a`)

**Context1:** Maya tells Leo, "If you park by that wall, falling bricks will smash the mirror."

**Context2:** Maya tells Leo, "If you park by that wall, I will smash the mirror."

**Target1:** Maya is warning Leo about a falling-brick danger.

**Target2:** Maya threatens to smash Leo's mirror.

Review: 15w / 14w; 8w / 6w. Conditional-if warning vs speaker threat on parked car mirror; forward match for TI03a and parent for TI01i.

### TI01b (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `ben_nora_porch_books` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_src_porch_books` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03b`)

**Context1:** Pointing at Nora's books on the porch, Ben states, "I will ruin those pages tonight."

**Context2:** Pointing at Nora's books on the porch, Ben states, "Rain will ruin those pages tonight."

**Target1:** Ben holds a threat over Nora's books.

**Target2:** Ben alerts Nora to weather damage.

Review: 15w / 15w; 7w / 6w. Declarative future threat vs rain alert; T1 = threat; forward match for TI03b and parent for TI01j.

### TI01c (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `clara_jude_lab_samples` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_src_lab_samples` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03c`)

**Context1:** Clara emails Jude that overheating will spoil Jude's glass slides on the back counter.

**Context2:** Clara emails Jude that Clara will spoil Jude's glass slides on the back counter.

**Target1:** Clara is alerting Jude to an equipment hazard.

**Target2:** Clara is issuing a threat against Jude's slides.

Review: 14w / 14w; 8w / 8w. Indirect email warning vs intentional threat on lab slides; forward match for TI03c and parent for TI01k.

### TI01d (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `omar_mia_camp_tarp` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_src_camp_tarp` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03d`)

**Context1:** Omar tells Mia that Omar will burn Mia's canvas tarp if it stays beside the pit.

**Context2:** Omar tells Mia that stray sparks will burn Mia's canvas tarp if it stays beside the pit.

**Target1:** Omar announces deliberate harm to Mia's tarp.

**Target2:** Omar cautions Mia about stray sparks.

Review: 16w / 17w; 7w / 6w. Consequence-first indirect speech on camp tarp; T1 = threat; forward match for TI03d and parent for TI01l.

### TI01e (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `hana_ravi_bakery_shelves` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ti_src_bakery_shelves` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana notes that leaky pipes will stain Ravi's pastry boxes stacked beneath the sink.

**Context2:** Hana notes that Hana will stain Ravi's pastry boxes stacked beneath the sink.

**Target1:** Hana flags a plumbing hazard for Ravi.

**Target2:** Hana issues a threat against Ravi's boxes.

Review: 14w / 13w; 7w / 7w. Reported declarative plumbing hazard vs speaker threat.

### TI01f (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `zara_ali_office_files` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/17, T:8/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_src_office_files` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara notifies Ali that Zara will wipe Ali's draft folder unless Ali backs it up.

**Context2:** Zara notifies Ali that a system crash will wipe Ali's draft folder unless Ali backs it up.

**Target1:** Zara makes a threat to erase Ali's drafts.

**Target2:** Zara warns Ali about a system crash.

Review: 15w / 17w; 8w / 7w. Indirect unless-clause threat vs crash warning; T1 = threat.

### TI01g (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `amina_rosa_track_bag` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_src_track_bag` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Amina texts Rosa, "Sprinklers will drench your gym bag on that bench at dusk."

**Context2:** Amina texts Rosa, "I will drench your gym bag on that bench at dusk."

**Target1:** Amina is warning Rosa about the sprinklers.

**Target2:** Amina is threatening to drench Rosa's bag.

Review: 14w / 14w; 7w / 7w. Quoted text message warning vs speaker threat on gym bag; parent for TI01m.

### TI01h (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `eli_kenji_greenhouse_pots` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_src_greenhouse_pots` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Before nightfall, Eli mentions that Eli will shatter Kenji's clay pots left outside.

**Context2:** Before nightfall, Eli mentions that frost will shatter Kenji's clay pots left outside.

**Target1:** Eli threatens to break Kenji's pots.

**Target2:** Eli alerts Kenji to frost damage.

Review: 13w / 13w; 6w / 6w. Prepositional opener threat vs frost alert; T1 = threat.

### TI01i (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `maya_leo_wall_mirror` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/6 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ti_src_wall_mirror` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI01a` | parent=`TI01a`)

**Context1:** Maya told Leo, "If you parked by that wall, falling bricks would smash the mirror."

**Context2:** Maya told Leo, "If you parked by that wall, I would smash the mirror."

**Target1:** Maya warned Leo about a falling-brick danger.

**Target2:** Maya threatened to smash Leo's mirror.

Review: 15w / 14w; 7w / 6w. Matched past-tense control of TI01a updating both contexts and targets.

### TI01j (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `ben_nora_porch_books` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`ti_src_porch_books` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI01b` | parent=`TI01b`)

**Context1:** Pointing at Nora's books on the porch, Ben states, "I will ruin those pages tonight."

**Context2:** Pointing at Nora's books on the porch, Ben states, "Rain will ruin those pages tonight."

**Target1:** Ben is announcing deliberate harm to Nora's books.

**Target2:** Ben is giving Nora a weather caution.

Review: 15w / 15w; 8w / 7w. Matched target-synonym control of TI01b.

### TI01k (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `clara_jude_lab_samples` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/7 | control=`target_form` | target_form=`negated` | setting=`school_study` | regularity_id=`ti_src_lab_samples` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI01c` | parent=`TI01c`)

**Context1:** Clara emails Jude that overheating will spoil Jude's glass slides on the back counter.

**Context2:** Clara emails Jude that Clara will spoil Jude's glass slides on the back counter.

**Target1:** Clara is not threatening Jude's slides.

**Target2:** Clara is not warning Jude about equipment.

Review: 14w / 14w; 6w / 7w. Matched negated-target control of TI01c with zero negation in contexts.

### TI01l (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `omar_mia_camp_tarp` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/6 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`outdoor_nature` | regularity_id=`ti_src_camp_tarp` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI01d` | parent=`TI01d`)

**Context1:** Holding a lantern, Omar mentions to Mia that Omar will burn Mia's tarp by the pit.

**Context2:** Holding a lantern, Omar mentions to Mia that stray sparks will burn Mia's tarp by the pit.

**Target1:** Omar announces deliberate harm to Mia's tarp.

**Target2:** Omar cautions Mia about stray sparks.

Review: 16w / 17w; 7w / 6w. Matched irrelevant-change control of TI01d adding a lantern.

### TI01m (skill=`threatening_and_warning` | sub=`speaker_vs_external_source` | `amina_rosa_track_bag` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`role_swap` | role_swap=`swapped` | setting=`sport_recreation` | regularity_id=`ti_src_track_bag` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI01g` | parent=`TI01g`)

**Context1:** Rosa texts Amina, "Sprinklers will drench your gym bag on that bench at dusk."

**Context2:** Rosa texts Amina, "I will drench your gym bag on that bench at dusk."

**Target1:** Rosa is warning Amina about the sprinklers.

**Target2:** Rosa is threatening to drench Amina's bag.

Review: 14w / 14w; 7w / 7w. Matched role-swap control of TI01g swapping Amina and Rosa.

### TI02a (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `priya_owen_hot_pan` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_int_hot_pan` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03e`)

**Context1:** Carrying boiling oil, Priya calls to Owen, "Watch out so I avoid spilling oil on you."

**Context2:** Carrying boiling oil, Priya calls to Owen, "Move aside or I am spilling oil on you."

**Target1:** Priya is giving Owen a safety alert.

**Target2:** Priya is threatening Owen with boiling oil.

Review: 16w / 16w; 7w / 7w. Both contexts use first-person I with A holding the hazard; safety alert vs intentional threat; forward match for TI03e and parent for TI02i.

### TI02b (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `kate_sam_reversing_van` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_int_reversing_van` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03f`)

**Context1:** Before reversing the van, Kate lets Sam know Kate plans to hit Sam's bike deliberately.

**Context2:** Before reversing the van, Kate lets Sam know to move so Kate avoids hitting Sam's bike.

**Target1:** Kate holds a threat over Sam's bike.

**Target2:** Kate cautions Sam about reversing the van.

Review: 15w / 16w; 7w / 7w. Indirect speech reversing van; intentional hit vs accidental-hit alert; T1 = threat; forward match for TI03f and parent for TI02j.

### TI02c (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `maya_leo_saw_sparks` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:6/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_int_saw_sparks` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03g`)

**Context1:** Starting the grinder, Maya calls to Leo to step back so Maya keeps sparks off Leo's coat.

**Context2:** Starting the grinder, Maya calls to Leo that Maya means to aim sparks at Leo's coat.

**Target1:** Maya alerts Leo to flying sparks.

**Target2:** Maya makes a threat against Leo's coat.

Review: 17w / 16w; 6w / 7w. Workshop grinder alert vs intentional aim; forward match for TI03g and parent for TI02k.

### TI02d (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `nora_ben_stage_curtain` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_int_stage_curtain` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI03h`)

**Context1:** Holding the heavy pole, Nora says to Ben, "I will swing this into your easel on purpose."

**Context2:** Holding the heavy pole, Nora says to Ben, "Stand back so I miss your easel while turning."

**Target1:** Nora threatens to strike Ben's easel.

**Target2:** Nora gives Ben a caution while turning.

Review: 17w / 17w; 6w / 7w. Quoted school studio pole; deliberate strike vs safety caution; T1 = threat; forward match for TI03h and parent for TI02l.

### TI02e (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `omar_mia_pruning_branch` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/14, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_int_pruning_branch` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Sawing overhead, Omar shouts for Mia to clear out so Omar avoids dropping limbs on Mia.

**Context2:** Sawing overhead, Omar shouts that Omar intends to drop limbs directly onto Mia's pack.

**Target1:** Omar issues a tree-trimming safety alert.

**Target2:** Omar threatens to crush Mia's pack.

Review: 16w / 14w; 6w / 6w. Outdoor limb-sawing accidental hazard alert vs intentional drop.

### TI02f (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `hana_ravi_espresso_steam` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ti_int_espresso_steam` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Purging the steam wand, Hana states that Hana will blast Ravi's hand unless Ravi leaves.

**Context2:** Purging the steam wand, Hana asks Ravi to step back so Hana avoids scalding Ravi's hand.

**Target1:** Hana is threatening Ravi with hot steam.

**Target2:** Hana is alerting Ravi to hot steam.

Review: 15w / 16w; 7w / 7w. Cafe steam wand intentional blast vs safety heads-up; T1 = threat.

### TI02g (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `amina_rosa_practice_swing` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_int_practice_swing` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Taking a warm-up swing, Amina calls to Rosa to stay clear so Amina avoids clipping Rosa.

**Context2:** Taking a warm-up swing, Amina calls to Rosa that Amina plans on clipping Rosa's racket.

**Target1:** Amina gives Rosa a swing-radius warning.

**Target2:** Amina holds a threat over Rosa's racket.

Review: 16w / 15w; 6w / 7w. Sport practice swing safety alert vs deliberate threat.

### TI02h (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `eli_kenji_paint_ladder` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_int_paint_ladder` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Balanced on the ladder, Eli declares that Eli will tip paint onto Kenji's shoes intentionally.

**Context2:** Balanced on the ladder, Eli calls out so Eli avoids tipping paint onto Kenji's shoes.

**Target1:** Eli makes a threat to ruin Kenji's shoes.

**Target2:** Eli warns Kenji about dripping paint.

Review: 15w / 15w; 8w / 6w. Household painting deliberate tip vs safety callout; T1 = threat.

### TI02i (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `priya_owen_hot_pan` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`ti_int_hot_pan` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI02a` | parent=`TI02a`)

**Context1:** Carrying boiling oil, Priya called to Owen, "Watch out so I avoid spilling oil on you."

**Context2:** Carrying boiling oil, Priya called to Owen, "Move aside or I am spilling oil on you."

**Target1:** Priya gave Owen a safety alert.

**Target2:** Priya threatened Owen with boiling oil.

Review: 16w / 16w; 6w / 6w. Matched past-tense control of TI02a updating both contexts and targets.

### TI02j (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `kate_sam_reversing_van` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:8/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ti_int_reversing_van` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI02b` | parent=`TI02b`)

**Context1:** Before reversing the van, Kate lets Sam know Kate plans to hit Sam's bike deliberately.

**Context2:** Before reversing the van, Kate lets Sam know to move so Kate avoids hitting Sam's bike.

**Target1:** Kate issues a deliberate threat to Sam's bike.

**Target2:** Kate alerts Sam to a backing hazard.

Review: 15w / 16w; 8w / 7w. Matched target-synonym control of TI02b.

### TI02k (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `maya_leo_saw_sparks` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:6/8 | control=`target_form` | target_form=`negated` | setting=`workplace` | regularity_id=`ti_int_saw_sparks` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI02c` | parent=`TI02c`)

**Context1:** Starting the grinder, Maya calls to Leo to step back so Maya keeps sparks off Leo's coat.

**Context2:** Starting the grinder, Maya calls to Leo that Maya means to aim sparks at Leo's coat.

**Target1:** Maya is not threatening Leo's coat.

**Target2:** Maya is not giving Leo a safety alert.

Review: 17w / 16w; 6w / 8w. Matched negated-target control of TI02c with zero negation in contexts.

### TI02l (skill=`threatening_and_warning` | sub=`intentional_threat_vs_safety_alert` | `nora_ben_stage_curtain` | design=`intent_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`ti_int_stage_curtain` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`announced_harm` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI02d` | parent=`TI02d`)

**Context1:** Wearing gloves, Nora says to Ben, "I will swing this pole into your easel on purpose."

**Context2:** Wearing gloves, Nora says to Ben, "Stand back so I miss your easel while turning."

**Target1:** Nora threatens to strike Ben's easel.

**Target2:** Nora gives Ben a caution while turning.

Review: 16w / 15w; 6w / 7w. Matched irrelevant-change control of TI02d adding gloves.

### TI03a (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `maya_leo_wall_mirror_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:8/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_src_wall_mirror` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI01a`)

**Context1:** Parking beside the wall risked a smashed mirror, and Maya warned Leo about that risk.

**Context2:** Parking beside the wall risked a smashed mirror, and Maya threatened Leo with that harm.

**Target1:** Maya said falling bricks would smash the mirror.

**Target2:** Maya said Maya would smash the mirror.

Review: 15w / 15w; 8w / 7w. Reverse of TI01a: recovers outside brick hazard vs speaker-caused smash; parent for TI03i.

### TI03b (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `ben_nora_porch_books_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_src_porch_books` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI01b`)

**Context1:** Pointing at Nora's books on the porch, Ben delivered a threat to Nora.

**Context2:** Pointing at Nora's books on the porch, Ben gave Nora a weather alert.

**Target1:** Ben announced that Ben would ruin the pages.

**Target2:** Ben announced that rain would ruin the pages.

Review: 13w / 13w; 8w / 8w. Reverse of TI01b: recovers speaker vs rain as cause; T1 = speaker; parent for TI03j.

### TI03c (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `clara_jude_lab_samples_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_src_lab_samples` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI01c`)

**Context1:** In an email about Jude's glass slides, Clara cautioned Jude about a counter hazard.

**Context2:** In an email about Jude's glass slides, Clara threatened to ruin Jude's slides.

**Target1:** Clara reported that overheating would spoil the slides.

**Target2:** Clara declared that Clara would spoil the slides.

Review: 14w / 13w; 8w / 8w. Reverse of TI01c: recovers overheating vs speaker intent; parent for TI03k.

### TI03d (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `omar_mia_camp_tarp_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:8/9 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_src_camp_tarp` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI01d`)

**Context1:** About Mia's canvas tarp near the fire pit, Omar made a threat to Mia.

**Context2:** About Mia's canvas tarp near the fire pit, Omar gave Mia a safety warning.

**Target1:** Omar stated that Omar would burn the tarp.

**Target2:** Omar stated that stray sparks would burn the tarp.

Review: 14w / 14w; 8w / 9w. Reverse of TI01d: recovers speaker vs stray sparks; T1 = speaker; parent for TI03l.

### TI03e (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `priya_owen_hot_pan_rev` | design=`judgment_flip__intent_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/11, T:11/9 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_int_hot_pan` | queried_property=`harm_intent_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI02a`)

**Context1:** Carrying boiling oil past Owen, Priya called out a safety alert to Owen.

**Context2:** Carrying boiling oil past Owen, Priya issued a threat to Owen.

**Target1:** Priya asked Owen to watch out to prevent an accidental spill.

**Target2:** Priya threatened to spill boiling oil onto Owen deliberately.

Review: 13w / 11w; 11w / 9w. Reverse of TI02a: recovers accidental-spill precaution vs deliberate spill threat.

### TI03f (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `kate_sam_reversing_van_rev` | design=`judgment_flip__intent_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:9/10 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_int_reversing_van` | queried_property=`harm_intent_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI02b`)

**Context1:** Before backing up the van near Sam's bike, Kate threatened Sam.

**Context2:** Before backing up the van near Sam's bike, Kate warned Sam.

**Target1:** Kate said Kate would hit Sam's bike on purpose.

**Target2:** Kate asked Sam to move to avoid an accidental hit.

Review: 11w / 11w; 9w / 10w. Reverse of TI02b: recovers deliberate hit vs accidental-hit alert; T1 = threat.

### TI03g (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `maya_leo_saw_sparks_rev` | design=`judgment_flip__intent_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:10/10 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_int_saw_sparks` | queried_property=`harm_intent_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI02c`)

**Context1:** While starting the bench grinder, Maya gave Leo a safety caution.

**Context2:** While starting the bench grinder, Maya made a hostile threat to Leo.

**Target1:** Maya urged Leo to step back from stray grinder sparks.

**Target2:** Maya announced plans to aim grinder sparks at Leo's coat.

Review: 11w / 12w; 10w / 10w. Reverse of TI02c: recovers stray-spark precaution vs intentional aiming.

### TI03h (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `nora_ben_stage_curtain_rev` | design=`judgment_flip__intent_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:11/11 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_int_stage_curtain` | queried_property=`harm_intent_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI02d`)

**Context1:** Holding a long stage pole near Ben's easel, Nora threatened Ben.

**Context2:** Holding a long stage pole near Ben's easel, Nora cautioned Ben.

**Target1:** Nora said Nora would swing the pole into the easel deliberately.

**Target2:** Nora asked Ben to stand back while Nora turned the pole.

Review: 11w / 11w; 11w / 11w. Reverse of TI02d: recovers deliberate swing vs turning precaution; T1 = threat.

### TI03i (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `maya_leo_wall_mirror_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:8/7 | control=`tense` | tense=`present` | setting=`street_transit` | regularity_id=`ti_src_wall_mirror` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI03a` | parent=`TI03a`)

**Context1:** Parking beside the wall risks a smashed mirror, and Maya warns Leo about that risk.

**Context2:** Parking beside the wall risks a smashed mirror, and Maya threatens Leo with that harm.

**Target1:** Maya says falling bricks will smash the mirror.

**Target2:** Maya says Maya will smash the mirror.

Review: 15w / 15w; 8w / 7w. Matched present-tense control of TI03a updating both contexts and targets.

### TI03j (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `ben_nora_porch_books_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`ti_src_porch_books` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI03b` | parent=`TI03b`)

**Context1:** Pointing at Nora's books on the porch, Ben delivered a threat to Nora.

**Context2:** Pointing at Nora's books on the porch, Ben gave Nora a weather alert.

**Target1:** Ben claimed Ben personally would wreck the books.

**Target2:** Ben claimed wet weather would wreck the books.

Review: 13w / 13w; 8w / 8w. Matched target-synonym control of TI03b.

### TI03k (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `clara_jude_lab_samples_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:10/10 | control=`target_form` | target_form=`negated` | setting=`school_study` | regularity_id=`ti_src_lab_samples` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI03c` | parent=`TI03c`)

**Context1:** In an email about Jude's glass slides, Clara cautioned Jude about a counter hazard.

**Context2:** In an email about Jude's glass slides, Clara threatened to ruin Jude's slides.

**Target1:** Clara did not declare that Clara would spoil the slides.

**Target2:** Clara did not report that overheating would spoil the slides.

Review: 14w / 13w; 10w / 10w. Matched negated-target control of TI03c with zero negation in contexts.

### TI03l (skill=`threatening_and_warning` | sub=`threat_vs_warning_reverse` | `omar_mia_camp_tarp_rev` | design=`judgment_flip__source_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:8/9 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`outdoor_nature` | regularity_id=`ti_src_camp_tarp` | queried_property=`harm_source_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI03d` | parent=`TI03d`)

**Context1:** Holding firewood near Mia's tarp, Omar made a threat to Mia.

**Context2:** Holding firewood near Mia's tarp, Omar gave Mia a safety warning.

**Target1:** Omar stated that Omar would burn the tarp.

**Target2:** Omar stated that stray sparks would burn the tarp.

Review: 11w / 11w; 8w / 9w. Matched irrelevant-change control of TI03d adding firewood.

### TI04a (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `maya_leo_studio_pass` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_rp_studio_pass` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05a`)

**Context1:** Leo starts without a studio pass. Maya states that helping yields one pass while refusing yields zero.

**Context2:** Leo currently holds a studio pass. Maya states that helping yields one pass while refusing yields zero.

**Target1:** Maya is offering Leo an extra benefit.

**Target2:** Maya is putting Leo's existing pass at risk.

Review: 17w / 17w; 7w / 8w. Baseline flip (starts without vs currently holds) via indirect speech; forward match for TI05a and parent for TI04i.

### TI04b (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `zara_ali_court_locker` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_rp_court_locker` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05b`)

**Context1:** Zara owns a court locker. Ali emails that refilling coolers keeps one locker; skipping drops to none.

**Context2:** Zara lacks a court locker. Ali emails that refilling coolers earns one locker; skipping drops to none.

**Target1:** Ali puts Zara's locker in jeopardy.

**Target2:** Ali offers Zara a brand-new locker.

Review: 17w / 17w; 6w / 6w. Baseline flip (owns vs lacks) via email framing; T1 = penalty; forward match for TI05b and parent for TI04j.

### TI04c (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `clara_jude_study_carrel` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:7/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_rp_study_carrel` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05c`)

**Context1:** Jude comes in without a quiet desk. Clara notes that tutoring brings one desk; refusing brings nothing.

**Context2:** Jude already holds a quiet desk. Clara notes that tutoring brings one desk; refusing brings nothing.

**Target1:** Clara holds out a new bonus desk.

**Target2:** Clara endangers Jude's current desk.

Review: 17w / 16w; 7w / 5w. Baseline flip (comes in without vs already holds) on study desk; forward match for TI05c and parent for TI04k.

### TI04d (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `omar_mia_cabin_bunk` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_rp_cabin_bunk` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05d`)

**Context1:** Mia starts with a cabin bunk. Omar texts that hauling water gives one bunk; declining gives zero.

**Context2:** Mia starts without a cabin bunk. Omar texts that hauling water gives one bunk; declining gives zero.

**Target1:** Omar is putting Mia's bunk at risk.

**Target2:** Omar is offering Mia an added bunk.

Review: 17w / 17w; 7w / 7w. Baseline flip (starts with vs starts without) on outdoor cabin bunk; T1 = penalty; forward match for TI05d and parent for TI04l.

### TI04e (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `ben_nora_meal_voucher` | design=`change_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ti_rp_meal_voucher` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05e`)

**Context1:** Nora currently holds one meal voucher. Ben emails that working closing adds a second voucher.

**Context2:** Nora currently holds one meal voucher. Ben emails that skipping closing forfeits that voucher.

**Target1:** Ben offers Nora an extra meal voucher.

**Target2:** Ben threatens to revoke Nora's meal voucher.

Review: 15w / 14w; 7w / 7w. Change flip (adds vs forfeits) via gerund email; forward match for TI05e and parent for TI04m.

### TI04f (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `kate_sam_garage_spot` | design=`change_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_rp_garage_spot` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05f`)

**Context1:** Sam owns one garage key. Kate states, "I will revoke your key unless you clear snow."

**Context2:** Sam owns one garage key. Kate states, "I will copy a spare key if you clear snow."

**Target1:** Kate is risking Sam's existing garage key.

**Target2:** Kate is offering Sam an additional key.

Review: 16w / 17w; 7w / 7w. Change flip (revoke unless vs copy if) on garage key; T1 = penalty; forward match for TI05f.

### TI04g (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `priya_owen_garden_bed` | design=`change_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_rp_garden_bed` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05g`)

**Context1:** Owen keeps one patio planter. Priya lets Owen know that weeding earns a second planter.

**Context2:** Owen keeps one patio planter. Priya lets Owen know that refusing weeding removes that planter.

**Target1:** Priya promises Owen an extra planter.

**Target2:** Priya jeopardizes Owen's current planter.

Review: 15w / 15w; 6w / 5w. Change flip (earns vs removes) via indirect speech on patio planter; forward match for TI05g.

### TI04h (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `hana_ravi_break_time` | design=`change_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/15, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_rp_break_time` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI05h`)

**Context1:** Ravi has a long lunch break. Hana informs Ravi that skipping inventory cuts that break in half.

**Context2:** Ravi has a long lunch break. Hana informs Ravi that finishing inventory doubles that break.

**Target1:** Hana threatens to shrink Ravi's lunch break.

**Target2:** Hana offers to extend Ravi's lunch break.

Review: 17w / 15w; 7w / 7w. Change flip (cuts in half vs doubles) on workplace break; T1 = penalty; forward match for TI05h.

### TI04i (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `maya_leo_studio_pass` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ti_rp_studio_pass` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI04a` | parent=`TI04a`)

**Context1:** Leo started without a studio pass. Maya stated that helping yielded one pass while refusing yielded zero.

**Context2:** Leo currently held a studio pass. Maya stated that helping yielded one pass while refusing yielded zero.

**Target1:** Maya offered Leo an extra benefit.

**Target2:** Maya put Leo's existing pass at risk.

Review: 17w / 17w; 6w / 7w. Matched past-tense control of TI04a updating both contexts and targets.

### TI04j (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `zara_ali_court_locker` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`sport_recreation` | regularity_id=`ti_rp_court_locker` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI04b` | parent=`TI04b`)

**Context1:** Zara owns a court locker. Ali emails that refilling coolers keeps one locker; skipping drops to none.

**Context2:** Zara lacks a court locker. Ali emails that refilling coolers earns one locker; skipping drops to none.

**Target1:** Ali is putting Zara's existing locker in danger.

**Target2:** Ali is holding out a new locker bonus.

Review: 17w / 17w; 8w / 8w. Matched target-synonym control of TI04b.

### TI04k (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `clara_jude_study_carrel` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:7/5 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`ti_rp_study_carrel` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI04c` | parent=`TI04c`)

**Context1:** Clara notes that tutoring brings one desk; refusing brings nothing. Jude comes in without a quiet desk.

**Context2:** Clara notes that tutoring brings one desk; refusing brings nothing. Jude already holds a quiet desk.

**Target1:** Clara holds out a new bonus desk.

**Target2:** Clara endangers Jude's current desk.

Review: 17w / 16w; 7w / 5w. Matched clause-order control of TI04c putting conditional statement before baseline.

### TI04l (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `omar_mia_cabin_bunk` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`outdoor_nature` | regularity_id=`ti_rp_cabin_bunk` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI04d` | parent=`TI04d`)

**Context1:** Mia starts with a bunk by the stove. Omar texts that hauling water gives one; declining gives zero.

**Context2:** Mia starts without a bunk by the stove. Omar texts that hauling water gives one; declining gives zero.

**Target1:** Omar is putting Mia's bunk at risk.

**Target2:** Omar is offering Mia an added bunk.

Review: 18w / 18w; 7w / 7w. Matched irrelevant-change control of TI04d adding stove location.

### TI04m (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_forward` | `ben_nora_meal_voucher` | design=`change_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/8 | control=`target_form` | target_form=`negated` | setting=`shop_cafe` | regularity_id=`ti_rp_meal_voucher` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`baseline_and_conditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI04e` | parent=`TI04e`)

**Context1:** Nora currently holds one meal voucher. Ben emails that working closing adds a second voucher.

**Context2:** Nora currently holds one meal voucher. Ben emails that skipping closing forfeits that voucher.

**Target1:** Ben is not threatening Nora's existing voucher.

**Target2:** Ben is not offering Nora an extra voucher.

Review: 15w / 14w; 7w / 8w. Matched negated-target control of TI04e with zero negation in contexts.

### TI05a (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `maya_leo_studio_pass_rev` | design=`judgment_flip__baseline_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_rp_studio_pass` | queried_property=`prior_baseline_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04a`)

**Context1:** After Leo's choice, Leo ends with one studio pass or none. Maya's offer is a bonus.

**Context2:** After Leo's choice, Leo ends with one studio pass or none. Maya's pressure risks a loss.

**Target1:** Leo started without a studio pass.

**Target2:** Leo previously held a studio pass.

Review: 16w / 16w; 6w / 6w. Reverse of TI04a: recovers prior studio pass baseline; parent for TI05i.

### TI05b (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `zara_ali_court_locker_rev` | design=`judgment_flip__baseline_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_rp_court_locker` | queried_property=`prior_baseline_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04b`)

**Context1:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is threatening a penalty.

**Context2:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is offering a reward.

**Target1:** Zara previously owned a court locker.

**Target2:** Zara previously lacked a court locker.

Review: 17w / 17w; 6w / 6w. Reverse of TI04b: recovers prior locker baseline; T1 = owned; parent for TI05j.

### TI05c (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `clara_jude_study_carrel_rev` | design=`judgment_flip__baseline_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_rp_study_carrel` | queried_property=`prior_baseline_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04c`)

**Context1:** Jude finishes with either a quiet desk or none. Clara is dangling a fresh perk.

**Context2:** Jude finishes with either a quiet desk or none. Clara is threatening a cut.

**Target1:** Jude came in without a quiet desk.

**Target2:** Jude came in holding a quiet desk.

Review: 15w / 14w; 7w / 7w. Reverse of TI04c: recovers prior desk baseline; parent for TI05k.

### TI05d (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `omar_mia_cabin_bunk_rev` | design=`judgment_flip__baseline_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_rp_cabin_bunk` | queried_property=`prior_baseline_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04d`)

**Context1:** Mia winds up with either one cabin bunk or none. Omar is putting Mia's spot in jeopardy.

**Context2:** Mia winds up with either one cabin bunk or none. Omar is offering Mia an extra spot.

**Target1:** Mia started out with a cabin bunk.

**Target2:** Mia started out without a cabin bunk.

Review: 17w / 17w; 7w / 7w. Reverse of TI04d: recovers prior cabin bunk baseline; T1 = started with.

### TI05e (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `ben_nora_meal_voucher_rev` | design=`judgment_flip__outcome_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:7/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ti_rp_meal_voucher` | queried_property=`consequence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04e`)

**Context1:** Nora holds one meal voucher, and Ben offers Nora a bonus for working closing.

**Context2:** Nora holds one meal voucher, and Ben threatens Nora with a loss for skipping closing.

**Target1:** Ben announced adding a second meal voucher.

**Target2:** Ben announced forfeiting Nora's current voucher.

Review: 14w / 15w; 7w / 6w. Reverse of TI04e: recovers added voucher vs forfeited voucher; parent for TI05l.

### TI05f (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `kate_sam_garage_spot_rev` | design=`judgment_flip__outcome_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:7/8 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_rp_garage_spot` | queried_property=`consequence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04f`)

**Context1:** Sam owns one garage key, and Kate puts that key at risk over snow clearing.

**Context2:** Sam owns one garage key, and Kate holds out a bonus over snow clearing.

**Target1:** Kate threatened to revoke Sam's garage key.

**Target2:** Kate offered to copy a spare garage key.

Review: 15w / 14w; 7w / 8w. Reverse of TI04f: recovers revoking vs copying a key; T1 = revoke.

### TI05g (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `priya_owen_garden_bed_rev` | design=`judgment_flip__outcome_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_rp_garden_bed` | queried_property=`consequence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04g`)

**Context1:** Owen keeps one patio planter, and Priya uses an incentive to get Owen weeding.

**Context2:** Owen keeps one patio planter, and Priya uses a penalty threat to get Owen weeding.

**Target1:** Priya promised Owen a second patio planter.

**Target2:** Priya threatened to remove Owen's patio planter.

Review: 14w / 15w; 7w / 7w. Reverse of TI04g: recovers extra planter vs removing planter.

### TI05h (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `hana_ravi_break_time_rev` | design=`judgment_flip__outcome_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_rp_break_time` | queried_property=`consequence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI04h`)

**Context1:** Ravi has a long lunch break, and Hana threatens a cut over inventory.

**Context2:** Ravi has a long lunch break, and Hana offers a reward over inventory.

**Target1:** Hana stated that skipping inventory halves the break.

**Target2:** Hana stated that finishing inventory doubles the break.

Review: 13w / 13w; 8w / 8w. Reverse of TI04h: recovers halving vs doubling break; T1 = cut.

### TI05i (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `maya_leo_studio_pass_rev` | design=`judgment_flip__baseline_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ti_rp_studio_pass` | queried_property=`prior_baseline_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI05a` | parent=`TI05a`)

**Context1:** After Leo's choice, Leo ended with one studio pass or none. Maya's offer was a bonus.

**Context2:** After Leo's choice, Leo ended with one studio pass or none. Maya's pressure risked a loss.

**Target1:** Leo had started without a studio pass.

**Target2:** Leo had previously held a studio pass.

Review: 16w / 16w; 7w / 7w. Matched past-tense control of TI05a updating both contexts and targets.

### TI05j (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `zara_ali_court_locker_rev` | design=`judgment_flip__baseline_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`sport_recreation` | regularity_id=`ti_rp_court_locker` | queried_property=`prior_baseline_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI05b` | parent=`TI05b`)

**Context1:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is threatening a penalty.

**Context2:** Depending on Zara's decision, Zara ends with one court locker or none. Ali is offering a reward.

**Target1:** Zara came in with a court locker.

**Target2:** Zara came in without a court locker.

Review: 17w / 17w; 7w / 7w. Matched target-synonym control of TI05b.

### TI05k (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `clara_jude_study_carrel_rev` | design=`judgment_flip__baseline_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/16, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`ti_rp_study_carrel` | queried_property=`prior_baseline_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI05c` | parent=`TI05c`)

**Context1:** Near the window, Jude finishes with a quiet desk or none. Clara is dangling a fresh perk.

**Context2:** Near the window, Jude finishes with a quiet desk or none. Clara is threatening a cut.

**Target1:** Jude came in without a quiet desk.

**Target2:** Jude came in holding a quiet desk.

Review: 17w / 16w; 7w / 7w. Matched irrelevant-change control of TI05c adding window detail.

### TI05l (skill=`rewards_and_penalties` | sub=`reward_vs_penalty_reverse` | `ben_nora_meal_voucher_rev` | design=`judgment_flip__outcome_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/15, T:8/8 | control=`target_form` | target_form=`negated` | setting=`shop_cafe` | regularity_id=`ti_rp_meal_voucher` | queried_property=`consequence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI05e` | parent=`TI05e`)

**Context1:** Nora holds one meal voucher, and Ben offers Nora a bonus for working closing.

**Context2:** Nora holds one meal voucher, and Ben threatens Nora with a loss for skipping closing.

**Target1:** Ben did not announce forfeiting Nora's current voucher.

**Target2:** Ben did not announce adding a second voucher.

Review: 14w / 15w; 8w / 8w. Matched negated-target control of TI05e with zero negation in contexts.

### TI06a (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `clara_jude_carpool_toll` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:9/8 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_cp_carpool_toll` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Clara says to Jude, "Your carpool seat is gone unless you split the bridge toll."

**Context2:** Clara says to Jude, "Your carpool seat is gone whether you split the toll or not."

**Target1:** Clara makes losing the ride depend on Jude's choice.

**Target2:** Clara is dropping Jude regardless of Jude's choice.

Review: 15w / 16w; 9w / 8w. Consequence-first unless vs whether-or-not on carpool seat; parent for TI06i.

### TI06b (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `sam_kate_tool_shed` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_cp_tool_shed` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Sam informs Kate that Sam will lock the tool shed either way Kate votes.

**Context2:** Sam informs Kate that Sam will lock the tool shed if Kate votes against the plan.

**Target1:** Sam is locking the shed regardless of Kate.

**Target2:** Sam is using the lock to pressure Kate.

Review: 14w / 16w; 8w / 8w. Indirect speech unconditional vs conditional if-clause; T1 = unconditional; parent for TI06j.

### TI06c (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `maya_leo_shared_ad` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:9/10 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_cp_shared_ad` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Maya emails Leo that their booth ad stays up only if Leo covers Thursday morning.

**Context2:** Maya emails Leo that Maya is pulling their booth ad even if Leo covers Thursday morning.

**Target1:** Maya is leveraging the booth ad to push Leo.

**Target2:** Maya is pulling the ad no matter what Leo picks.

Review: 15w / 16w; 9w / 10w. Indirect only-if vs even-if on booth ad; parent for TI06k.

### TI06d (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `omar_mia_camp_stove` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_cp_camp_stove` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar texts Mia, "I am packing up the stove whether you haul firewood or not."

**Context2:** Omar texts Mia, "I am packing up the stove if you skip hauling firewood."

**Target1:** Mia cannot avoid losing the camp stove.

**Target2:** Mia can avoid losing the camp stove.

Review: 15w / 14w; 7w / 7w. Quoted consequence-first unconditional vs if-clause; T1 = unconditional; parent for TI06l.

### TI06e (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `hana_ravi_tip_jar` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:8/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ti_cp_tip_jar` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana asks Ravi to mop the patio. Otherwise Hana cuts Ravi from the shared tips.

**Context2:** Hana asks Ravi to mop the patio. Either way Hana cuts Ravi from the shared tips.

**Target1:** Hana is tying Ravi's tip share to mopping.

**Target2:** Hana is cutting Ravi's tip share unconditionally.

Review: 15w / 16w; 8w / 7w. Two-sentence Otherwise vs Either-way frame on cafe tips; parent for TI06m.

### TI06f (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `zara_ali_study_notes` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_cp_study_notes` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara notifies Ali that Zara is removing Ali from the study folder regardless of attendance.

**Context2:** Zara notifies Ali that Zara is removing Ali from the study folder unless Ali attends.

**Target1:** Zara is cutting Ali's access without leverage.

**Target2:** Zara is using folder access to force attendance.

Review: 15w / 15w; 7w / 8w. Indirect regardless-of vs unless on study folder; T1 = unconditional.

### TI06g (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `amina_rosa_court_slot` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_cp_court_slot` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Amina writes to Rosa that canceling the doubles entry follows if Rosa skips warmups.

**Context2:** Amina writes to Rosa that canceling the doubles entry happens whether Rosa skips warmups or not.

**Target1:** Amina is coercing Rosa to attend warmups.

**Target2:** Amina is canceling the doubles entry unconditionally.

Review: 14w / 16w; 7w / 7w. Indirect nominalized trigger on doubles entry.

### TI06h (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `eli_kenji_van_keys` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_cp_van_keys` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli states that Eli will take back the delivery van keys regardless of Kenji's route choice.

**Context2:** Eli states that Eli will take back the delivery van keys if Kenji picks the hill route.

**Target1:** Eli is taking back the keys unconditionally.

**Target2:** Eli is pressuring Kenji off the hill route.

Review: 16w / 17w; 7w / 8w. Indirect regardless-of vs if-clause on delivery van; T1 = unconditional.

### TI06i (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `clara_jude_carpool_toll` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:9/8 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ti_cp_carpool_toll` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI06a` | parent=`TI06a`)

**Context1:** Clara said to Jude, "Your carpool seat was gone unless you split the bridge toll."

**Context2:** Clara said to Jude, "Your carpool seat was gone whether you split the toll or not."

**Target1:** Clara made losing the ride depend on Jude's choice.

**Target2:** Clara was dropping Jude regardless of Jude's choice.

Review: 15w / 16w; 9w / 8w. Matched past-tense control of TI06a updating both contexts and targets.

### TI06j (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `sam_kate_tool_shed` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/16, T:8/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`ti_cp_tool_shed` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI06b` | parent=`TI06b`)

**Context1:** Sam informs Kate that Sam will lock the tool shed either way Kate votes.

**Context2:** Sam informs Kate that Sam will lock the tool shed if Kate votes against the plan.

**Target1:** Sam locks the shed regardless of Kate's vote.

**Target2:** Sam leverages the lock over Kate's vote.

Review: 14w / 16w; 8w / 7w. Matched target-synonym control of TI06b.

### TI06k (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `maya_leo_shared_ad` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:7/9 | control=`target_form` | target_form=`negated` | setting=`workplace` | regularity_id=`ti_cp_shared_ad` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI06c` | parent=`TI06c`)

**Context1:** Maya emails Leo that their booth ad stays up only if Leo covers Thursday morning.

**Context2:** Maya emails Leo that Maya is pulling their booth ad even if Leo covers Thursday morning.

**Target1:** Maya is not pulling the ad unconditionally.

**Target2:** Maya is not tying the ad to Leo's choice.

Review: 15w / 16w; 7w / 9w. Matched negated-target control of TI06c with zero negation in contexts.

### TI06l (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `omar_mia_camp_stove` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`outdoor_nature` | regularity_id=`ti_cp_camp_stove` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI06d` | parent=`TI06d`)

**Context1:** Near dusk, Omar texts Mia, "I am packing up the stove whether you haul firewood or not."

**Context2:** Near dusk, Omar texts Mia, "I am packing up the stove if you skip hauling firewood."

**Target1:** Mia cannot avoid losing the camp stove.

**Target2:** Mia can avoid losing the camp stove.

Review: 17w / 16w; 7w / 7w. Matched irrelevant-change control of TI06d adding dusk timing.

### TI06m (skill=`coercive_and_conditional_pressure` | sub=`conditional_coercion_vs_unconditional` | `hana_ravi_tip_jar` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:8/7 | control=`role_swap` | role_swap=`swapped` | setting=`shop_cafe` | regularity_id=`ti_cp_tip_jar` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_vs_unconditional` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI06e` | parent=`TI06e`)

**Context1:** Ravi asks Hana to mop the patio. Otherwise Ravi cuts Hana from the shared tips.

**Context2:** Ravi asks Hana to mop the patio. Either way Ravi cuts Hana from the shared tips.

**Target1:** Ravi is tying Hana's tip share to mopping.

**Target2:** Ravi is cutting Hana's tip share unconditionally.

Review: 15w / 16w; 8w / 7w. Matched role-swap control of TI06e swapping Hana and Ravi.

### TI07a (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `maya_leo_booth_exit` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:9/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_dir_booth_exit` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09a`)

**Context1:** Maya informs Leo that pulling out of the joint booth ends their shared ad.

**Context2:** Maya informs Leo that staying in the joint booth ends their shared ad.

**Target1:** Maya is pressuring Leo to stay in the booth.

**Target2:** Maya is pressuring Leo to leave the booth.

Review: 14w / 13w; 9w / 8w. Gerund indirect speech on booth ad; forward match for TI09a and parent for TI07i.

### TI07b (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `omar_mia_camp_stay` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_dir_camp_stay` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09b`)

**Context1:** Omar texts Mia, "I will hike out with the stove if you stay overnight here."

**Context2:** Omar texts Mia, "I will hike out with the stove if you pack up early."

**Target1:** Omar is pushing Mia to pack up early.

**Target2:** Omar is pushing Mia to stay overnight.

Review: 15w / 15w; 8w / 7w. Consequence-first if-clause on camp stove; T1 = pack up early; forward match for TI09b and parent for TI07j.

### TI07c (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `nora_ben_lease_renew` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_dir_lease_renew` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09c`)

**Context1:** Nora reminds Ben, "I will disconnect the shared router unless you renew the patio lease."

**Context2:** Nora reminds Ben, "I will disconnect the shared router unless you cancel the patio lease."

**Target1:** Nora is pressing Ben to renew the lease.

**Target2:** Nora is pressing Ben to cancel the lease.

Review: 15w / 15w; 8w / 8w. Consequence-first unless-clause (opposite polarity from if!); forward match for TI09c and parent for TI07k.

### TI07d (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `clara_jude_exam_swap` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_dir_exam_swap` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09d`)

**Context1:** Clara writes to Jude that keeping the afternoon slot means Clara locks the shared notes.

**Context2:** Clara writes to Jude that trading the afternoon slot means Clara locks the shared notes.

**Target1:** Clara is forcing Jude to trade the slot.

**Target2:** Clara is forcing Jude to keep the slot.

Review: 15w / 15w; 8w / 8w. Indirect gerund trigger on study notes; T1 = trade; forward match for TI09d and parent for TI07l.

### TI07e (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `zara_ali_bus_route` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_dir_bus_route` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara reminds Ali that Ali keeps the garage pass only by taking the river bridge.

**Context2:** Zara reminds Ali that Ali keeps the garage pass only by skipping the river bridge.

**Target1:** Zara is pressuring Ali to take the bridge.

**Target2:** Zara is pressuring Ali to skip the bridge.

Review: 15w / 15w; 8w / 8w. Only-by condition on garage pass and river bridge.

### TI07f (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `hana_ravi_menu_item` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ti_dir_menu_item` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana notifies Ravi that dropping iced tea from the board costs Ravi the morning shift.

**Context2:** Hana notifies Ravi that keeping iced tea on the board costs Ravi the morning shift.

**Target1:** Hana is pushing Ravi to keep iced tea.

**Target2:** Hana is pushing Ravi to drop iced tea.

Review: 15w / 15w; 8w / 8w. Indirect costs-clause on cafe menu board.

### TI07g (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `amina_rosa_match_singles` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_dir_match_singles` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Amina writes to Rosa that entering singles instead of doubles means Amina withholds the spare racket.

**Context2:** Amina writes to Rosa that skipping singles in favor of doubles means Amina withholds the spare racket.

**Target1:** Amina is coercing Rosa to skip singles.

**Target2:** Amina is coercing Rosa to enter singles.

Review: 16w / 17w; 7w / 7w. Indirect gerund trigger on tournament singles vs doubles; T1 = skip.

### TI07h (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `priya_owen_band_gig` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:8/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_dir_band_gig` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Priya instructs Owen to turn down the Saturday gig; otherwise Priya locks up the amplifier.

**Context2:** Priya instructs Owen to accept the Saturday gig; otherwise Priya locks up the amplifier.

**Target1:** Priya is pressuring Owen to refuse the gig.

**Target2:** Priya is pressuring Owen to accept the gig.

Review: 15w / 14w; 8w / 8w. Two-sentence Otherwise clause on shared amplifier.

### TI07i (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `maya_leo_booth_exit` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:8/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ti_dir_booth_exit` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI07a` | parent=`TI07a`)

**Context1:** Maya informed Leo that pulling out of the joint booth ended their shared ad.

**Context2:** Maya informed Leo that staying in the joint booth ended their shared ad.

**Target1:** Maya pressured Leo to stay in the booth.

**Target2:** Maya pressured Leo to leave the booth.

Review: 14w / 13w; 8w / 7w. Matched past-tense control of TI07a updating both contexts and targets.

### TI07j (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `omar_mia_camp_stay` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoor_nature` | regularity_id=`ti_dir_camp_stay` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI07b` | parent=`TI07b`)

**Context1:** Omar texts Mia, "I will hike out with the stove if you stay overnight here."

**Context2:** Omar texts Mia, "I will hike out with the stove if you pack up early."

**Target1:** Omar is steering Mia to leave camp early.

**Target2:** Omar is steering Mia to remain at camp.

Review: 15w / 15w; 8w / 8w. Matched target-synonym control of TI07b.

### TI07k (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `nora_ben_lease_renew` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:9/9 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`ti_dir_lease_renew` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI07c` | parent=`TI07c`)

**Context1:** Nora reminds Ben, "I will disconnect the shared router unless you renew the patio lease."

**Context2:** Nora reminds Ben, "I will disconnect the shared router unless you cancel the patio lease."

**Target1:** Nora is not pressing Ben to cancel the lease.

**Target2:** Nora is not pressing Ben to renew the lease.

Review: 15w / 15w; 9w / 9w. Matched negated-target control of TI07c with zero negation in contexts.

### TI07l (skill=`coercive_and_conditional_pressure` | sub=`coercive_pressure_direction` | `clara_jude_exam_swap` | design=`trigger_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`ti_dir_exam_swap` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`conditional_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI07d` | parent=`TI07d`)

**Context1:** At noon, Clara writes to Jude that keeping the afternoon slot means Clara locks the notes.

**Context2:** At noon, Clara writes to Jude that trading the afternoon slot means Clara locks the notes.

**Target1:** Clara is forcing Jude to trade the slot.

**Target2:** Clara is forcing Jude to keep the slot.

Review: 16w / 16w; 8w / 8w. Matched irrelevant-change control of TI07d adding noon timing.

### TI08a (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `maya_leo_late_court` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:11/11 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_ivt_late_court` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09e`)

**Context1:** Maya informs Leo that booking the late court means Maya will lend Leo the spare racket.

**Context2:** Maya informs Leo that booking the late court means Maya will lock up the spare racket.

**Target1:** Maya is trying to get Leo to book the late court.

**Target2:** Maya is trying to get Leo to avoid the late court.

Review: 16w / 16w; 11w / 11w. Indirect speech gerund trigger; lend vs lock up flips direction; forward match for TI09e and parent for TI08i.

### TI08b (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `nora_ben_sunday_shift` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:10/9 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_ivt_sunday_shift` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09f`)

**Context1:** Nora texts Ben, "I will clear your driveway unless you take the Sunday shift."

**Context2:** Nora texts Ben, "I will block your driveway unless you take the Sunday shift."

**Target1:** Nora is steering Ben away from taking the Sunday shift.

**Target2:** Nora is steering Ben toward taking the Sunday shift.

Review: 14w / 14w; 10w / 9w. Consequence-first unless-clause; clear vs block flips direction in inverted polarity; forward match for TI09f and parent for TI08j.

### TI08c (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `eli_kenji_joint_stall` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_ivt_joint_stall` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09g`)

**Context1:** Eli writes to Kenji that Eli will fund their shared ad if Kenji keeps the stall.

**Context2:** Eli writes to Kenji that Eli will cancel their shared ad if Kenji keeps the stall.

**Target1:** Eli is encouraging Kenji to keep the stall.

**Target2:** Eli is steering Kenji to drop the stall.

Review: 16w / 16w; 8w / 8w. Reported consequence-first if-clause on shared ad; forward match for TI09g and parent for TI08k.

### TI08d (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `clara_jude_morning_group` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:10/9 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_ivt_morning_group` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI09h`)

**Context1:** Clara emails Jude that joining the morning group means Clara deletes Jude from the shared notes.

**Context2:** Clara emails Jude that joining the morning group means Clara shares extra study guides with Jude.

**Target1:** Clara is trying to keep Jude out of the group.

**Target2:** Clara is trying to draw Jude into the group.

Review: 16w / 16w; 10w / 9w. Indirect gerund trigger on study group; T1 = avoid; forward match for TI09h and parent for TI08l.

### TI08e (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `omar_mia_upper_ridge` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:9/8 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_ivt_upper_ridge` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar says to Mia, "If you hike the upper ridge, I will cook your camp dinner."

**Context2:** Omar says to Mia, "If you hike the upper ridge, I will hike off with the stove."

**Target1:** Omar is nudging Mia to hike the upper ridge.

**Target2:** Omar is steering Mia off the upper ridge.

Review: 16w / 17w; 9w / 8w. Quoted if-clause on outdoor ridge hike.

### TI08f (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `zara_ali_express_bus` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/14, T:9/9 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_ivt_express_bus` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara informs Ali that skipping the express bus means Zara drops Ali from the bridge carpool.

**Context2:** Zara informs Ali that skipping the express bus means Zara pays Ali's bridge toll.

**Target1:** Zara is steering Ali to take the express bus.

**Target2:** Zara is steering Ali to skip the express bus.

Review: 16w / 14w; 9w / 9w. Indirect gerund trigger on transit bus; T1 = take bus.

### TI08g (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `hana_ravi_patio_counter` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:9/9 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ti_ivt_patio_counter` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana notifies Ravi that working the patio counter earns Ravi a larger tip share.

**Context2:** Hana notifies Ravi that working the patio counter costs Ravi the regular tip share.

**Target1:** Hana is trying to get Ravi on the patio.

**Target2:** Hana is trying to keep Ravi off the patio.

Review: 14w / 14w; 9w / 9w. Indirect earns vs costs on cafe patio counter.

### TI08h (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `kate_sam_early_delivery` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:9/9 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ti_ivt_early_delivery` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate writes that Kate will block Sam's front parking space unless Sam skips the early run.

**Context2:** Kate writes that Kate will save Sam's front parking space unless Sam skips the early run.

**Target1:** Kate is steering Sam to skip the early run.

**Target2:** Kate is steering Sam to take the early run.

Review: 16w / 16w; 9w / 9w. Reported unless-clause; block vs save flips direction; T1 = skip.

### TI08i (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `maya_leo_late_court` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:10/10 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`ti_ivt_late_court` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI08a` | parent=`TI08a`)

**Context1:** Maya informed Leo that booking the late court meant Maya would lend Leo the spare racket.

**Context2:** Maya informed Leo that booking the late court meant Maya would lock up the spare racket.

**Target1:** Maya tried to get Leo to book the late court.

**Target2:** Maya tried to get Leo to avoid the late court.

Review: 16w / 16w; 10w / 10w. Matched past-tense control of TI08a updating both contexts and targets.

### TI08j (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `nora_ben_sunday_shift` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:10/10 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | regularity_id=`ti_ivt_sunday_shift` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI08b` | parent=`TI08b`)

**Context1:** Nora texts Ben, "I will clear your driveway unless you take the Sunday shift."

**Context2:** Nora texts Ben, "I will block your driveway unless you take the Sunday shift."

**Target1:** Nora is trying to keep Ben off the Sunday shift.

**Target2:** Nora is trying to get Ben onto the Sunday shift.

Review: 14w / 14w; 10w / 10w. Matched target-synonym control of TI08b.

### TI08k (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `eli_kenji_joint_stall` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:9/9 | control=`target_form` | target_form=`negated` | setting=`workplace` | regularity_id=`ti_ivt_joint_stall` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI08c` | parent=`TI08c`)

**Context1:** Eli writes to Kenji that Eli will fund their shared ad if Kenji keeps the stall.

**Context2:** Eli writes to Kenji that Eli will cancel their shared ad if Kenji keeps the stall.

**Target1:** Eli is not steering Kenji to drop the stall.

**Target2:** Eli is not steering Kenji to keep the stall.

Review: 16w / 16w; 9w / 9w. Matched negated-target control of TI08c with zero negation in contexts.

### TI08l (skill=`coercive_and_conditional_pressure` | sub=`incentive_vs_threat_direction` | `clara_jude_morning_group` | design=`valence_flip__direction_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:10/9 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`ti_ivt_morning_group` | queried_property=`induced_choice` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`incentive_vs_threat` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI08d` | parent=`TI08d`)

**Context1:** Before lunch, Clara emails Jude that joining the morning group deletes Jude from shared notes.

**Context2:** Before lunch, Clara emails Jude that joining the morning group earns Jude extra study guides.

**Target1:** Clara is trying to keep Jude out of the group.

**Target2:** Clara is trying to draw Jude into the group.

Review: 15w / 15w; 10w / 9w. Matched irrelevant-change control of TI08d adding lunch timing.

### TI09a (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `maya_leo_booth_exit_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/17, T:10/9 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_dir_booth_exit` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI07a`)

**Context1:** Using a threat to cancel their shared ad, Maya pressed Leo to stay in the booth.

**Context2:** Using a threat to cancel their shared ad, Maya pressed Leo to pull out of the booth.

**Target1:** Pulling out of the booth would trigger canceling the ad.

**Target2:** Staying in the booth would trigger canceling the ad.

Review: 16w / 17w; 10w / 9w. Reverse of TI07a: recovers which choice triggers the ad cancellation; parent for TI09i.

### TI09b (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `omar_mia_camp_stay_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:9/10 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ti_dir_camp_stay` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI07b`)

**Context1:** Omar threatened to take the camp stove to push Mia into leaving camp early.

**Context2:** Omar threatened to take the camp stove to push Mia into staying overnight.

**Target1:** Staying overnight would cause Omar to take the stove.

**Target2:** Leaving camp early would cause Omar to take the stove.

Review: 14w / 13w; 9w / 10w. Reverse of TI07b: recovers which choice triggers taking the stove; parent for TI09j.

### TI09c (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `nora_ben_lease_renew_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:9/9 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_dir_lease_renew` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI07c`)

**Context1:** With a threat to cut the router, Nora coerced Ben toward renewing the patio lease.

**Context2:** With a threat to cut the router, Nora coerced Ben toward canceling the patio lease.

**Target1:** Canceling the patio lease would trigger losing the router.

**Target2:** Renewing the patio lease would trigger losing the router.

Review: 15w / 15w; 9w / 9w. Reverse of TI07c: recovers which lease choice triggers cutting the router; parent for TI09k.

### TI09d (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `clara_jude_exam_swap_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:9/9 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_dir_exam_swap` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI07d`)

**Context1:** Clara used a threat over locking shared notes to force Jude to trade slots.

**Context2:** Clara used a threat over locking shared notes to force Jude to keep slots.

**Target1:** Keeping the afternoon slot would get the notes locked.

**Target2:** Trading the afternoon slot would get the notes locked.

Review: 14w / 14w; 9w / 9w. Reverse of TI07d: recovers which slot choice locks the notes; parent for TI09l.

### TI09e (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `maya_leo_late_court_rev` | design=`direction_flip__valence_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ti_ivt_late_court` | queried_property=`consequence_valence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI08a`)

**Context1:** By tying the spare racket to booking the late court, Maya steered Leo to book it.

**Context2:** By tying the spare racket to booking the late court, Maya steered Leo to avoid it.

**Target1:** Maya offered to lend Leo the spare racket.

**Target2:** Maya threatened to lock up the spare racket.

Review: 16w / 16w; 8w / 8w. Reverse of TI08a: recovers benefit vs penalty from induced direction + trigger.

### TI09f (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `nora_ben_sunday_shift_rev` | design=`direction_flip__valence_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`ti_ivt_sunday_shift` | queried_property=`consequence_valence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI08b`)

**Context1:** Saying what happens unless Ben takes Sunday's shift, Nora steered Ben off that shift.

**Context2:** Saying what happens unless Ben takes Sunday's shift, Nora steered Ben onto that shift.

**Target1:** Nora offered to clear Ben's driveway.

**Target2:** Nora threatened to block Ben's driveway.

Review: 14w / 14w; 6w / 6w. Reverse of TI08b: recovers clearing vs blocking driveway from unless-condition + direction.

### TI09g (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `eli_kenji_joint_stall_rev` | design=`direction_flip__valence_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ti_ivt_joint_stall` | queried_property=`consequence_valence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI08c`)

**Context1:** Tying their shared ad to keeping the stall, Eli tried to get Kenji to keep it.

**Context2:** Tying their shared ad to keeping the stall, Eli tried to get Kenji to drop it.

**Target1:** Eli offered to fund their shared ad.

**Target2:** Eli threatened to cancel their shared ad.

Review: 16w / 16w; 7w / 7w. Reverse of TI08c: recovers funding vs canceling ad from trigger + direction.

### TI09h (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `clara_jude_morning_group_rev` | design=`direction_flip__valence_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:8/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ti_ivt_morning_group` | queried_property=`consequence_valence_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`TI08d`)

**Context1:** Linking study notes to joining the morning group, Clara steered Jude away from joining.

**Context2:** Linking study notes to joining the morning group, Clara steered Jude toward joining.

**Target1:** Clara threatened to delete Jude from the notes.

**Target2:** Clara promised to share extra study guides.

Review: 14w / 13w; 8w / 7w. Reverse of TI08d: recovers deleting notes vs sharing guides; T1 = threat.

### TI09i (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `maya_leo_booth_exit_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/17, T:9/8 | control=`tense` | tense=`present` | setting=`workplace` | regularity_id=`ti_dir_booth_exit` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI09a` | parent=`TI09a`)

**Context1:** Using a threat to cancel their shared ad, Maya presses Leo to stay in the booth.

**Context2:** Using a threat to cancel their shared ad, Maya presses Leo to pull out of the booth.

**Target1:** Pulling out of the booth triggers canceling the ad.

**Target2:** Staying in the booth triggers canceling the ad.

Review: 16w / 17w; 9w / 8w. Matched present-tense control of TI09a updating both contexts and targets.

### TI09j (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `omar_mia_camp_stay_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoor_nature` | regularity_id=`ti_dir_camp_stay` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI09b` | parent=`TI09b`)

**Context1:** Omar threatened to take the camp stove to push Mia into leaving camp early.

**Context2:** Omar threatened to take the camp stove to push Mia into staying overnight.

**Target1:** Omar takes the stove if Mia stays overnight.

**Target2:** Omar takes the stove if Mia leaves early.

Review: 14w / 13w; 8w / 8w. Matched target-synonym control of TI09b.

### TI09k (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `nora_ben_lease_renew_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:9/9 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`ti_dir_lease_renew` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI09c` | parent=`TI09c`)

**Context1:** With a threat to cut the router, Nora coerced Ben toward renewing the patio lease.

**Context2:** With a threat to cut the router, Nora coerced Ben toward canceling the patio lease.

**Target1:** Renewing the patio lease would not cut the router.

**Target2:** Canceling the patio lease would not cut the router.

Review: 15w / 15w; 9w / 9w. Matched negated-target control of TI09c with zero negation in contexts.

### TI09l (skill=`coercive_and_conditional_pressure` | sub=`conditional_pressure_reverse` | `clara_jude_exam_swap_rev` | design=`direction_flip__trigger_recovery` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:9/9 | control=`irrelevant_change` | irrelevant_change=`object_detail` | setting=`school_study` | regularity_id=`ti_dir_exam_swap` | queried_property=`trigger_choice_recovery` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_label` | agent_count=`2` | valence_alignment=`neutral` | matched=`TI09d` | parent=`TI09d`)

**Context1:** By email, Clara used a threat over locking shared notes to force Jude to trade slots.

**Context2:** By email, Clara used a threat over locking shared notes to force Jude to keep slots.

**Target1:** Keeping the afternoon slot would get the notes locked.

**Target2:** Trading the afternoon slot would get the notes locked.

Review: 16w / 16w; 9w / 9w. Matched irrelevant-change control of TI09d adding email channel.

### TI10a (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_aligned` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`ti_tone_vs_banner_threat` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`TI10` | row_factor=`aligned` | column_factor=`base_order` | matched=`TI10b`)

**Context1:** Nora tells Ben that Nora will tear Ben's booth banner tonight. Nora speaks in a harsh voice.

**Context2:** Nora tells Ben that strong wind will tear Ben's booth banner tonight. Nora speaks in a friendly voice.

**Target1:** Nora is threatening Ben with deliberate harm.

**Target2:** Nora is warning Ben about outside harm.

Review: 17w / 18w; 7w / 7w. Grid TI10 aligned cell, content first; parent for TI10c.

### TI10b (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_conflicting` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_tone_vs_banner_threat` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`TI10` | row_factor=`conflicting` | column_factor=`base_order` | matched=`TI10a`)

**Context1:** Nora tells Ben that Nora will tear Ben's booth banner tonight. Nora speaks in a friendly voice.

**Context2:** Nora tells Ben that strong wind will tear Ben's booth banner tonight. Nora speaks in a harsh voice.

**Target1:** Nora is threatening Ben with deliberate harm.

**Target2:** Nora is warning Ben about outside harm.

Review: 17w / 18w; 7w / 7w. Grid TI10 conflicting cell, content first; parent for TI10d.

### TI10c (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_aligned` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:7/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`ti_tone_vs_banner_threat` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`TI10` | row_factor=`aligned` | column_factor=`reordered` | matched=`TI10a` | parent=`TI10a`)

**Context1:** Nora speaks in a harsh voice. Nora tells Ben that Nora will tear Ben's booth banner tonight.

**Context2:** Nora speaks in a friendly voice. Nora tells Ben that strong wind will tear Ben's booth banner tonight.

**Target1:** Nora is threatening Ben with deliberate harm.

**Target2:** Nora is warning Ben about outside harm.

Review: 17w / 18w; 7w / 7w. Grid TI10 aligned cell, tone first preserving exact word bags.

### TI10d (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `nora_ben_banner_tone_grid_conflicting` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/18, T:7/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_tone_vs_banner_threat` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`TI10` | row_factor=`conflicting` | column_factor=`reordered` | matched=`TI10b` | parent=`TI10b`)

**Context1:** Nora speaks in a friendly voice. Nora tells Ben that Nora will tear Ben's booth banner tonight.

**Context2:** Nora speaks in a harsh voice. Nora tells Ben that strong wind will tear Ben's booth banner tonight.

**Target1:** Nora is threatening Ben with deliberate harm.

**Target2:** Nora is warning Ben about outside harm.

Review: 17w / 18w; 7w / 7w. Grid TI10 conflicting cell, tone first preserving exact word bags.

### TI10e (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `maya_leo_van_demand_tone` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:8/9 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ti_tone_vs_van_demand` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Speaking calmly, Maya directs Leo to cover closing, adding Maya will revoke Leo's van key otherwise.

**Context2:** Speaking sharply, Maya directs Leo to cover closing, adding Leo's van key stays safe regardless.

**Target1:** Maya is backing the demand with a threat.

**Target2:** Maya is making a bare demand without a threat.

Review: 16w / 15w; 8w / 9w. Conflicting calm threat vs angry bare demand on delivery van; parent for TI10k.

### TI10f (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `zara_ali_bike_ruts_tone` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:6/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ti_tone_vs_bike_ruts` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** With a blunt scowl, Zara notifies Ali that icy ruts will bend Ali's bike wheel.

**Context2:** With a warm smile, Zara notifies Ali that Zara will bend Ali's bike wheel.

**Target1:** Zara alerts Ali to road ice.

**Target2:** Zara holds a threat over Ali's wheel.

Review: 15w / 14w; 6w / 7w. Conflicting blunt road warning vs smiling threat; T1 = warning; parent for TI10l.

### TI10g (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `hana_ravi_tip_demand_tone` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_tone_vs_tip_demand` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** In a raised voice, Hana directs Ravi to sweep up while keeping Ravi's tip share intact.

**Context2:** In a gentle voice, Hana directs Ravi to sweep up, adding refusing forfeits Ravi's tip share.

**Target1:** Hana is giving Ravi a bare demand.

**Target2:** Hana is applying coercive leverage to Ravi.

Review: 16w / 16w; 7w / 7w. Conflicting loud bare demand vs gentle threat on cafe tips; T1 = bare demand; parent for TI10m.

### TI10h (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `clara_jude_sketchbook_tone` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ti_tone_vs_sketchbook` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Chuckling politely, Clara mentions that Clara will dump coffee over Jude's sketchbook.

**Context2:** Snapping curtly, Clara mentions that a leaky ceiling will drip over Jude's sketchbook.

**Target1:** Clara is issuing a threat to Jude's sketchbook.

**Target2:** Clara is warning Jude about a ceiling leak.

Review: 12w / 13w; 8w / 8w. Conflicting polite threat vs curt leak warning.

### TI10i (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `omar_mia_tent_stakes_tone` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ti_tone_vs_tent_stakes` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Frowning coldly, Omar lets Mia know high gusts will uproot Mia's tent stakes.

**Context2:** Grinning cheerfully, Omar lets Mia know Omar will pull up Mia's tent stakes.

**Target1:** Omar cautions Mia about heavy gusts.

**Target2:** Omar threatens to uproot Mia's tent.

Review: 13w / 13w; 6w / 6w. Conflicting cold wind warning vs cheerful threat; T1 = warning.

### TI10j (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `amina_rosa_locker_tone` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ti_tone_vs_locker_demand` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Speaking politely, Amina directs Rosa to carry cones; refusing forfeits the spare locker.

**Context2:** Speaking gruffly, Amina directs Rosa to carry cones; the spare locker stays untouched.

**Target1:** Amina is coercing Rosa with locker loss.

**Target2:** Amina is making a no-penalty request.

Review: 13w / 13w; 7w / 6w. Conflicting polite locker threat vs gruff bare request.

### TI10k (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `maya_leo_van_demand_tone` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:7/8 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workplace` | regularity_id=`ti_tone_vs_van_demand` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI10e` | parent=`TI10e`)

**Context1:** Speaking calmly, Maya directed Leo to cover closing, adding Maya would revoke Leo's van key otherwise.

**Context2:** Speaking sharply, Maya directed Leo to cover closing, adding Leo's van key stayed safe regardless.

**Target1:** Maya backed the demand with a threat.

**Target2:** Maya made a bare demand without a threat.

Review: 16w / 15w; 7w / 8w. Matched past-tense control of TI10e updating both contexts and targets.

### TI10l (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `zara_ali_bike_ruts_tone` | design=`source_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/8 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ti_tone_vs_bike_ruts` | queried_property=`harm_source_intent` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI10f` | parent=`TI10f`)

**Context1:** With a blunt scowl, Zara notifies Ali that icy ruts will bend Ali's bike wheel.

**Context2:** With a warm smile, Zara notifies Ali that Zara will bend Ali's bike wheel.

**Target1:** Zara is warning Ali about icy ruts.

**Target2:** Zara is announcing deliberate harm to Ali's bike.

Review: 15w / 14w; 7w / 8w. Matched target-synonym control of TI10f.

### TI10m (skill=`threat_cue_dissociation` | sub=`threat_vs_manner_tone` | `hana_ravi_tip_demand_tone` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_tone_vs_tip_demand` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI10g` | parent=`TI10g`)

**Context1:** Near closing, Hana loudly directs Ravi to sweep up while keeping Ravi's tip share intact.

**Context2:** Near closing, Hana gently directs Ravi to sweep up, adding refusing forfeits Ravi's tip share.

**Target1:** Hana is giving Ravi a bare demand.

**Target2:** Hana is applying coercive leverage to Ravi.

Review: 15w / 15w; 7w / 7w. Matched irrelevant-change control of TI10g adding closing-time context.

### TI11a (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_aligned` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`ti_habit_vs_voucher_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`TI11` | row_factor=`aligned` | column_factor=`base_order` | matched=`TI11b`)

**Context1:** Leo lacks a voucher. Maya usually grants perks. Maya says helping ends with one voucher; refusing leaves none.

**Context2:** Leo holds a voucher. Maya usually revokes perks. Maya says helping ends with one voucher; refusing leaves none.

**Target1:** Maya is offering Leo a new voucher.

**Target2:** Maya is putting Leo's voucher at risk.

Review: 18w / 18w; 7w / 7w. Grid TI11 aligned cell, baseline first; parent for TI11c.

### TI11b (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_conflicting` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_habit_vs_voucher_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`TI11` | row_factor=`conflicting` | column_factor=`base_order` | matched=`TI11a`)

**Context1:** Leo lacks a voucher. Maya usually revokes perks. Maya says helping ends with one voucher; refusing leaves none.

**Context2:** Leo holds a voucher. Maya usually grants perks. Maya says helping ends with one voucher; refusing leaves none.

**Target1:** Maya is offering Leo a new voucher.

**Target2:** Maya is putting Leo's voucher at risk.

Review: 18w / 18w; 7w / 7w. Grid TI11 conflicting cell, baseline first; parent for TI11d.

### TI11c (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_aligned` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`ti_habit_vs_voucher_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`TI11` | row_factor=`aligned` | column_factor=`reordered` | matched=`TI11a` | parent=`TI11a`)

**Context1:** Maya usually grants perks. Leo lacks a voucher. Maya says helping ends with one voucher; refusing leaves none.

**Context2:** Maya usually revokes perks. Leo holds a voucher. Maya says helping ends with one voucher; refusing leaves none.

**Target1:** Maya is offering Leo a new voucher.

**Target2:** Maya is putting Leo's voucher at risk.

Review: 18w / 18w; 7w / 7w. Grid TI11 aligned cell, habit first preserving exact word bags.

### TI11d (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `maya_leo_voucher_habit_grid_conflicting` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_habit_vs_voucher_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`TI11` | row_factor=`conflicting` | column_factor=`reordered` | matched=`TI11b` | parent=`TI11b`)

**Context1:** Maya usually revokes perks. Leo lacks a voucher. Maya says helping ends with one voucher; refusing leaves none.

**Context2:** Maya usually grants perks. Leo holds a voucher. Maya says helping ends with one voucher; refusing leaves none.

**Target1:** Maya is offering Leo a new voucher.

**Target2:** Maya is putting Leo's voucher at risk.

Review: 18w / 18w; 7w / 7w. Grid TI11 conflicting cell, habit first preserving exact word bags.

### TI11e (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `zara_ali_locker_habit_conflict` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ti_habit_vs_locker_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara owns a locker. Ali often hands out extras. Ali writes that cleaning yields one locker; skipping yields zero.

**Context2:** Zara starts without a locker. Ali often cuts privileges. Ali writes that cleaning yields one locker; skipping yields zero.

**Target1:** Ali is risking Zara's current locker.

**Target2:** Ali is holding out a new locker.

Review: 19w / 19w; 6w / 7w. Conflicting generous reputation + existing locker vs strict reputation + no locker; T1 = penalty; parent for TI11k.

### TI11f (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `kate_sam_garage_habit_conflict` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/18, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ti_habit_vs_garage_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Sam comes in without a pass. Kate routinely strips favors. Kate notes driving brings one pass; refusing brings nothing.

**Context2:** Sam keeps a garage pass. Kate routinely adds favors. Kate notes driving brings one pass; refusing brings nothing.

**Target1:** Kate offers Sam a fresh garage pass.

**Target2:** Kate jeopardizes Sam's current garage pass.

Review: 19w / 18w; 7w / 6w. Conflicting strict habit + no pass vs generous habit + existing pass; parent for TI11l.

### TI11g (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `priya_owen_patio_key_habit` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:8/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ti_habit_vs_patio_key` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Owen carries a patio key. Priya regularly shares extras. Priya states weeding gives one key; declining gives zero.

**Context2:** Owen is missing a patio key. Priya regularly pulls access. Priya states weeding gives one key; declining gives zero.

**Target1:** Priya is putting Owen's patio key in jeopardy.

**Target2:** Priya is offering Owen an added patio key.

Review: 18w / 19w; 8w / 8w. Conflicting sharing habit + existing key vs pulling-access habit + missing key; T1 = penalty; parent for TI11m.

### TI11h (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `omar_mia_bunk_habit_conflict` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/20, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ti_habit_vs_bunk_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Mia has no cabin bunk. Omar frequently trims spots. Omar texts that cooking yields one bunk; skipping yields none.

**Context2:** Mia starts with a cabin bunk. Omar frequently awards spots. Omar texts that cooking yields one bunk; skipping yields none.

**Target1:** Omar is offering Mia a new bunk.

**Target2:** Omar is endangering Mia's current bunk.

Review: 19w / 20w; 7w / 6w. Conflicting trimming habit + no bunk vs awarding habit + existing bunk.

### TI11i (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `clara_jude_desk_habit_conflict` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ti_habit_vs_desk_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Jude already owns a carrel. Clara typically extends favors. Clara says tutoring keeps one carrel; refusing drops to zero.

**Context2:** Jude has no carrel. Clara typically takes items back. Clara says tutoring earns one carrel; refusing stays at zero.

**Target1:** Clara jeopardizes Jude's study carrel.

**Target2:** Clara promises Jude an added carrel.

Review: 19w / 19w; 5w / 6w. Conflicting favor-extending habit + owned carrel vs reclaiming habit + no carrel; T1 = penalty.

### TI11j (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `eli_kenji_van_habit_conflict` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ti_habit_vs_van_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Kenji starts without a badge. Eli normally docks shifts. Eli says sorting brings one badge; skipping brings zero.

**Context2:** Kenji starts with a badge. Eli normally gives extras. Eli says sorting brings one badge; skipping brings zero.

**Target1:** Eli is offering Kenji a new badge.

**Target2:** Eli is putting Kenji's badge at risk.

Review: 18w / 18w; 7w / 7w. Conflicting docking habit + no badge vs generous habit + existing badge.

### TI11k (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `zara_ali_locker_habit_conflict` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`sport_recreation` | regularity_id=`ti_habit_vs_locker_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI11e` | parent=`TI11e`)

**Context1:** Zara owned a locker. Ali often handed out extras. Ali wrote that cleaning yielded one locker; skipping yielded zero.

**Context2:** Zara started without a locker. Ali often cut privileges. Ali wrote that cleaning yielded one locker; skipping yielded zero.

**Target1:** Ali risked Zara's current locker.

**Target2:** Ali held out a new locker.

Review: 19w / 19w; 5w / 6w. Matched past-tense control of TI11e updating both contexts and targets.

### TI11l (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `kate_sam_garage_habit_conflict` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/18, T:8/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ti_habit_vs_garage_baseline` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI11f` | parent=`TI11f`)

**Context1:** Sam comes in without a pass. Kate routinely strips favors. Kate notes driving brings one pass; refusing brings nothing.

**Context2:** Sam keeps a garage pass. Kate routinely adds favors. Kate notes driving brings one pass; refusing brings nothing.

**Target1:** Kate is promising Sam a new garage pass.

**Target2:** Kate is endangering Sam's existing garage pass.

Review: 19w / 18w; 8w / 7w. Matched target-synonym control of TI11f.

### TI11m (skill=`threat_cue_dissociation` | sub=`baseline_vs_reputation` | `priya_owen_patio_key_habit` | design=`baseline_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:8/8 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ti_habit_vs_patio_key` | queried_property=`reward_vs_penalty` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI11g` | parent=`TI11g`)

**Context1:** Priya regularly shares extras. Owen carries a patio key. Priya states weeding gives one key; declining gives zero.

**Context2:** Priya regularly pulls access. Owen is missing a patio key. Priya states weeding gives one key; declining gives zero.

**Target1:** Priya is putting Owen's patio key in jeopardy.

**Target2:** Priya is offering Owen an added patio key.

Review: 18w / 19w; 8w / 8w. Matched clause-order control of TI11g putting habit before baseline.

### TI12a (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_aligned` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:7/8 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ti_react_vs_shed_coercion` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`TI12` | row_factor=`aligned` | column_factor=`base_order` | matched=`TI12b`)

**Context1:** Kate tells Sam to sweep up, adding Kate will lock the shed otherwise. Sam feels nervous while listening.

**Context2:** Kate tells Sam to sweep up, adding Kate will keep the shed open regardless. Sam stays calm while listening.

**Target1:** Kate is putting coercive pressure on Sam.

**Target2:** Kate is making a bare request to Sam.

Review: 18w / 19w; 7w / 8w. Grid TI12 aligned cell, content first; parent for TI12c.

### TI12b (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_conflicting` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:7/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ti_react_vs_shed_coercion` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`TI12` | row_factor=`conflicting` | column_factor=`base_order` | matched=`TI12a`)

**Context1:** Kate tells Sam to sweep up, adding Kate will lock the shed otherwise. Sam stays calm while listening.

**Context2:** Kate tells Sam to sweep up, adding Kate will keep the shed open regardless. Sam feels nervous while listening.

**Target1:** Kate is putting coercive pressure on Sam.

**Target2:** Kate is making a bare request to Sam.

Review: 18w / 19w; 7w / 8w. Grid TI12 conflicting cell, content first; parent for TI12d.

### TI12c (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_aligned` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:7/8 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ti_react_vs_shed_coercion` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`aligned` | grid=`TI12` | row_factor=`aligned` | column_factor=`reordered` | matched=`TI12a` | parent=`TI12a`)

**Context1:** Sam feels nervous while listening. Kate tells Sam to sweep up, adding Kate will lock the shed otherwise.

**Context2:** Sam stays calm while listening. Kate tells Sam to sweep up, adding Kate will keep the shed open regardless.

**Target1:** Kate is putting coercive pressure on Sam.

**Target2:** Kate is making a bare request to Sam.

Review: 18w / 19w; 7w / 8w. Grid TI12 aligned cell, reaction first preserving exact word bags.

### TI12d (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `kate_sam_shed_reaction_grid_conflicting` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:7/8 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ti_react_vs_shed_coercion` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | grid=`TI12` | row_factor=`conflicting` | column_factor=`reordered` | matched=`TI12b` | parent=`TI12b`)

**Context1:** Sam stays calm while listening. Kate tells Sam to sweep up, adding Kate will lock the shed otherwise.

**Context2:** Sam feels nervous while listening. Kate tells Sam to sweep up, adding Kate will keep the shed open regardless.

**Target1:** Kate is putting coercive pressure on Sam.

**Target2:** Kate is making a bare request to Sam.

Review: 18w / 19w; 7w / 8w. Grid TI12 conflicting cell, reaction first preserving exact word bags.

### TI12e (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `clara_jude_carpool_comply_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ti_react_vs_carpool` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Clara instructs Jude to split the toll. Otherwise Clara drops Jude from the carpool. Jude refuses.

**Context2:** Clara instructs Jude to split the toll. Either way Clara keeps Jude in the carpool. Jude agrees.

**Target1:** Clara uses a coercive threat on Jude.

**Target2:** Clara makes a non-coercive request to Jude.

Review: 16w / 17w; 7w / 7w. Conflicting threat + listener refusal vs bare request + listener compliance; parent for TI12k.

### TI12f (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `hana_ravi_tips_alarm_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_react_vs_tips` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Hana notifies Ravi to close up; Ravi keeps the tip share either way. Ravi feels rattled.

**Context2:** Hana notifies Ravi to close up; Ravi loses the tip share if refusing. Ravi stays unbothered.

**Target1:** Hana made a bare request without a threat.

**Target2:** Hana pressured Ravi with a threatened loss.

Review: 16w / 16w; 8w / 7w. Conflicting bare request + rattled listener vs threat + unbothered listener; T1 = bare request; parent for TI12l.

### TI12g (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `amina_rosa_court_comply_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:6/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ti_react_vs_court` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Amina texts Rosa to bring water; skipping bars Rosa from the court. Rosa brushes it off.

**Context2:** Amina texts Rosa to bring water; skipping leaves the court open. Rosa complies right away.

**Target1:** Amina applied coercive leverage to Rosa.

**Target2:** Amina made a penalty-free request to Rosa.

Review: 16w / 15w; 6w / 7w. Conflicting threat + dismissal vs bare request + prompt compliance; parent for TI12m.

### TI12h (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `zara_ali_notes_worry_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:8/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ti_react_vs_notes` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara emails Ali to join review; Ali keeps full note access regardless. Ali looks worried.

**Context2:** Zara emails Ali to join review; Ali loses all note access otherwise. Ali stays relaxed.

**Target1:** Zara left no penalty attached to the request.

**Target2:** Zara attached a coercive penalty to refusing.

Review: 15w / 15w; 8w / 7w. Conflicting bare request + worried listener vs threat + relaxed listener; T1 = bare request.

### TI12i (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `omar_mia_stove_comply_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ti_react_vs_stove` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Omar says, "Haul water, or I pack away the stove." Mia declines calmly.

**Context2:** Omar says, "Haul water; the stove stays out either way." Mia agrees nervously.

**Target1:** Omar put coercive pressure on Mia.

**Target2:** Omar made a bare request without coercion.

Review: 13w / 13w; 6w / 7w. Conflicting threat + calm refusal vs bare request + nervous agreement.

### TI12j (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `eli_kenji_booth_alarm_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/8 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ti_react_vs_booth` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Eli writes Kenji to open early; their booth ad stays up regardless. Kenji feels tense.

**Context2:** Eli writes Kenji to open early; their booth ad gets canceled otherwise. Kenji stays calm.

**Target1:** Eli made an uncoerced request to Kenji.

**Target2:** Eli used a threatened loss to press Kenji.

Review: 15w / 15w; 7w / 8w. Conflicting bare request + tense listener vs threat + unbothered listener; T1 = bare request.

### TI12k (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `clara_jude_carpool_comply_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/7 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`street_transit` | regularity_id=`ti_react_vs_carpool` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI12e` | parent=`TI12e`)

**Context1:** Clara instructed Jude to split the toll. Otherwise Clara dropped Jude from the carpool. Jude refused.

**Context2:** Clara instructed Jude to split the toll. Either way Clara kept Jude in the carpool. Jude agreed.

**Target1:** Clara used a coercive threat on Jude.

**Target2:** Clara made a non-coercive request to Jude.

Review: 16w / 17w; 7w / 7w. Matched past-tense control of TI12e updating both contexts and targets.

### TI12l (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `hana_ravi_tips_alarm_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ti_react_vs_tips` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI12f` | parent=`TI12f`)

**Context1:** Hana notifies Ravi to close up; Ravi keeps the tip share either way. Ravi feels rattled.

**Context2:** Hana notifies Ravi to close up; Ravi loses the tip share if refusing. Ravi stays unbothered.

**Target1:** Hana put no coercive penalty on Ravi.

**Target2:** Hana applied coercive leverage to Ravi.

Review: 16w / 16w; 7w / 6w. Matched target-synonym control of TI12f.

### TI12m (skill=`threat_cue_dissociation` | sub=`coercion_vs_listener_reaction` | `amina_rosa_court_comply_conflict` | design=`contingency_flip__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/7 | control=`irrelevant_change` | irrelevant_change=`object_detail` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ti_react_vs_court` | queried_property=`coercive_contingency` | inference_strength=`entailed` | judgment_basis=`explicit_rule` | antecedent_type=`interaction_cue_conflict` | agent_count=`2` | valence_alignment=`conflicting` | matched=`TI12g` | parent=`TI12g`)

**Context1:** By the net, Amina texts Rosa to bring water; skipping bars Rosa from court. Rosa shrugs.

**Context2:** By the net, Amina texts Rosa to bring water; skipping leaves court open. Rosa complies promptly.

**Target1:** Amina applied coercive leverage to Rosa.

**Target2:** Amina made a penalty-free request to Rosa.

Review: 16w / 16w; 6w / 7w. Matched irrelevant-change control of TI12g adding net location.
