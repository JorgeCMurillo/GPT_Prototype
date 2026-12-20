# Emotion and appraisal family draft — v0.1 (156 pairs: 104 core + 52 matched controls; 2 grids)

Design draft for `emotion_and_appraisal`, Family 6 of 6 planned families in `agent_properties_pilot`.

- **Weighting:** `category (agent_properties) -> family (emotion_and_appraisal) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step emotional appraisals driven by explicit goals and blocked progress, valence-independent expectation violations, and perceived or averted threats (including both complementary relief designs and reverse diagnostics for goal, expectation, and prior concern). Uses mutually exclusive emotion contrasts and stative-safe controls (zero `context_voice=passive`).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `goal_outcome_and_blocked_progress` | `goal_satisfaction_and_disappointment`, `blocked_progress_and_frustration`, `reverse_goal_from_emotion` | Drafted | `EA01a–EA03l` | 36 (24 core + 12 ctrl) |
| `expectation_and_surprise` | `neutral_expectation_violation`, `pleasant_and_unpleasant_surprise`, `reverse_expectation_from_surprise` | Drafted | `EA04a–EA06l` | 36 (24 core + 12 ctrl) |
| `threat_fear_and_relief` | `perceived_threat_and_fear`, `averted_threat_relief_varied_concern`, `averted_threat_relief_varied_resolution`, `reverse_prior_concern_from_relief` | Drafted | `EA07a–EA10l` | 48 (32 core + 16 ctrl) |
| `emotion_cue_dissociation` | `conventional_valence_vs_explicit_goal`, `ownership_or_stake_vs_prior_worry`, `desirability_vs_expectation_in_surprise` | Drafted | `EA11a–EA13l` | 36 (24 core + 12 ctrl; 2 grids) |
| **Total** | **13 sub-scenarios drafted** | **Drafted** | **`EA01a–EA13l`** | **156 (104 core + 52 ctrl; 2 grids)** |

---

## Skill 1: `goal_outcome_and_blocked_progress` (`EA01a–EA03l`, 3 sub-scenarios, 36 pairs)

*Plain definition: Tests how meeting or missing an explicit goal yields gladness vs. disappointment, how ongoing obstacles interrupting a goal yield frustration vs. calm/satisfaction, and reverse goal diagnosis from emotion.*

### Sub-scenario 1.1: `goal_satisfaction_and_disappointment` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When an outcome fulfills an explicitly stated goal, the agent is pleased/glad/delighted; when it misses that goal, the agent is disappointed/let down/dismayed.*
*Explicit conditions: Goal is stated directly; outcomes include neutral/reversed-valence events so surface sentiment alone fails.*
*Required background: Emotional valence tracks goal satisfaction rather than generic positivity.*
*Strongest alternative: Generic sentiment heuristic mapping sun/winning to glad and rain/sold-out to disappointed regardless of the agent's stated goal.*
*Expected invariant: Clause reordering, past tense, target synonyms, and irrelevant details preserve goal-outcome emotion.*

### EA01a (`goal_satisfaction_and_disappointment` | `ben_rain_vs_sun_goal` | `goal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_weather` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA03a` | `setting=outdoor_nature`)
- **C1:** Ben hoped for rain all morning, and steady rain arrives.
- **C2:** Ben hoped for sun all morning, and steady rain arrives.
- **T1:** Ben is pleased.
- **T2:** Ben is disappointed.
- **Notes:** 10w / 10w; 3w / 3w. Neutral rain outcome matching vs missing goal; forward match for EA03a and parent for EA01i.

### EA01b (`goal_satisfaction_and_disappointment` | `rosa_rye_bread_stock` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_shop` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA03b` | `setting=shop_cafe`)
- **C1:** Rosa came to buy rye bread, and one fresh loaf remains.
- **C2:** Rosa came to buy rye bread, and every loaf sold out.
- **T1:** Rosa looks happy.
- **T2:** Rosa looks let down.
- **Notes:** 11w / 11w; 3w / 4w. Bakery stock meets vs misses goal; forward match for EA03b and parent for EA01j.

### EA01c (`goal_satisfaction_and_disappointment` | `nora_meeting_canceled` | `goal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_meeting` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA03c` | `setting=workplace`)
- **C1:** When the Friday meeting gets canceled, Nora had hoped to skip it.
- **C2:** When the Friday meeting gets canceled, Nora had hoped to attend it.
- **T1:** Nora grows glad.
- **T2:** Nora grows dismayed.
- **Notes:** 12w / 12w; 3w / 3w. Canceled meeting matches vs misses goal; forward match for EA03c.

### EA01d (`goal_satisfaction_and_disappointment` | `eli_bus_arrival_goal` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_transit` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Eli ran to catch the last train, and its doors stay open.
- **C2:** Eli ran to catch the last train, and its doors pull away.
- **T1:** Eli is delighted.
- **T2:** Eli is downcast.
- **Notes:** 12w / 12w; 3w / 3w. Catching vs missing last train; parent for EA01k.

### EA01e (`goal_satisfaction_and_disappointment` | `amina_track_qualify` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_contest` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** After training hard for the final race, Amina wins a lane.
- **C2:** After training hard for the final race, Amina misses the cut.
- **T1:** Amina looks cheerful.
- **T2:** Amina looks disheartened.
- **Notes:** 11w / 11w; 3w / 3w. Making vs missing final race lane.

### EA01f (`goal_satisfaction_and_disappointment` | `sam_exam_threshold` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_exam` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After studying all week for the exam, Sam clears the passing score.
- **C2:** After studying all week for the exam, Sam falls short of passing.
- **T1:** Sam is thrilled.
- **T2:** Sam is disappointed.
- **Notes:** 12w / 12w; 3w / 3w. Clearing vs falling short of exam passing score; parent for EA01l.

### EA01g (`goal_satisfaction_and_disappointment` | `hana_cake_bake` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_bake` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** After baking bread for family dinner, Hana sees the loaf rise high.
- **C2:** After baking bread for family dinner, Hana sees the loaf turn flat.
- **T1:** Hana feels glad.
- **T2:** Hana feels disappointed.
- **Notes:** 12w / 12w; 3w / 3w. High-risen vs flat dinner loaf.

### EA01h (`goal_satisfaction_and_disappointment` | `jude_seeds_sprout` | `goal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_goal_garden` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Jude wanted cool mist over his seedlings, and cool mist rolls in.
- **C2:** Jude wanted warm dry air over his seedlings, and cool mist rolls in.
- **T1:** Jude is pleased.
- **T2:** Jude is dismayed.
- **Notes:** 12w / 13w; 3w / 3w. Cool mist matches vs misses garden goal.

### EA01i (`goal_satisfaction_and_disappointment` | `ben_rain_vs_sun_goal` | `goal_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EA01a`)
- **C1:** Steady rain arrives, and Ben hoped for rain all morning.
- **C2:** Steady rain arrives, and Ben hoped for sun all morning.
- **T1:** Ben is pleased.
- **T2:** Ben is disappointed.
- **Notes:** 10w / 10w; 3w / 3w. Matched clause-order control of EA01a preserving exact word bags.

### EA01j (`goal_satisfaction_and_disappointment` | `rosa_rye_bread_stock` | `outcome_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA01b`)
- **C1:** Rosa came to buy rye bread, and one fresh loaf remained.
- **C2:** Rosa came to buy rye bread, and every loaf sold out.
- **T1:** Rosa looked happy.
- **T2:** Rosa looked let down.
- **Notes:** 11w / 11w; 3w / 4w. Matched past-tense control of EA01b updating both contexts and targets.

### EA01k (`goal_satisfaction_and_disappointment` | `eli_bus_arrival_goal` | `outcome_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EA01d`)
- **C1:** Eli ran to catch the last train, and its doors stay open.
- **C2:** Eli ran to catch the last train, and its doors pull away.
- **T1:** Eli feels glad.
- **T2:** Eli feels let down.
- **Notes:** 12w / 12w; 3w / 4w. Matched target-synonym control replacing delighted/downcast.

### EA01l (`goal_satisfaction_and_disappointment` | `sam_exam_threshold` | `outcome_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA01f`)
- **C1:** After studying all week with a blue pen for the exam, Sam clears the passing score.
- **C2:** After studying all week with a blue pen for the exam, Sam falls short of passing.
- **T1:** Sam is thrilled.
- **T2:** Sam is disappointed.
- **Notes:** 16w / 16w; 3w / 3w. Matched irrelevant-change control adding blue pen detail.

---

### Sub-scenario 1.2: `blocked_progress_and_frustration` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Ongoing obstacles interrupting active goal progress trigger frustration/annoyance/irritation/exasperation, whereas smooth progress keeps the agent calm/satisfied/composed.*
*Explicit conditions: Active immediate goal with repeated or stalled progress vs. unobstructed smooth progress; mutually exclusive targets only.*
*Required background: Being thwarted mid-task generates frustration distinct from final defeat or fear.*
*Strongest alternative: Generic negative valence matching words like `"jam"` or `"noise"`; balanced by neutral framing and varied synonyms.*
*Expected invariant: Clause reordering, past tense, synonym predicates, and target negation preserve frustration judgments.*

### EA02a (`blocked_progress_and_frustration` | `owen_printer_jam` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_printer` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA03d` | `setting=workplace`)
- **C1:** Owen rushes to print his report, and the printer jams every page.
- **C2:** Owen rushes to print his report, and the printer prints every page.
- **T1:** Owen looks frustrated.
- **T2:** Owen looks calm.
- **Notes:** 12w / 12w; 3w / 3w. Printer jams vs prints smoothly; forward match for EA03d and parent for EA02i.

### EA02b (`blocked_progress_and_frustration` | `priya_essay_noise` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_noise` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Priya tries to finish her essay as loud noise stalls every line.
- **C2:** Priya tries to finish her essay as steady quiet helps every line.
- **T1:** Priya is annoyed.
- **T2:** Priya is satisfied.
- **Notes:** 12w / 12w; 3w / 3w. Loud noise stalls vs steady quiet helps essay; parent for EA02j.

### EA02c (`blocked_progress_and_frustration` | `amina_zipper_stuck` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_zipper` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Amina hurries to dress, and her coat zipper snags over and over.
- **C2:** Amina hurries to dress, and her coat zipper glides straight up easily.
- **T1:** Amina becomes exasperated.
- **T2:** Amina remains composed.
- **Notes:** 12w / 12w; 3w / 3w. Repeatedly snagging vs gliding coat zipper; parent for EA02k.

### EA02d (`blocked_progress_and_frustration` | `ali_traffic_gridlock` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_traffic` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** While hurrying to a clinic visit, Ali watches every street light turn red.
- **C2:** While hurrying to a clinic visit, Ali watches every street light stay green.
- **T1:** Ali grows irritated.
- **T2:** Ali stays at ease.
- **Notes:** 13w / 13w; 3w / 4w. Red lights stalling vs green lights flowing; parent for EA02l.

### EA02e (`blocked_progress_and_frustration` | `clara_wifi_drops` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_wifi` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** While sending a client file at the cafe, Clara watches the connection drop repeatedly.
- **C2:** While sending a client file at the cafe, Clara watches the connection upload smoothly.
- **T1:** Clara grows impatient.
- **T2:** Clara stays content.
- **Notes:** 14w / 14w; 3w / 3w. Dropping vs smooth cafe connection.

### EA02f (`blocked_progress_and_frustration` | `kenji_tennis_rain` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_court` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Kenji sets up his match, and drifting fog pauses play every five minutes.
- **C2:** Kenji sets up his match, and clear skies keep play moving nonstop.
- **T1:** Kenji becomes aggravated.
- **T2:** Kenji remains relaxed.
- **Notes:** 13w / 12w; 3w / 3w. Fog pausing vs clear skies moving tennis match.

### EA02g (`blocked_progress_and_frustration` | `zara_jar_lid` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_lid` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** While dinner boils over, Zara twists the stuck sauce lid repeatedly.
- **C2:** While dinner simmers, Zara twists the loose sauce lid straight off.
- **T1:** Zara looks frustrated.
- **T2:** Zara looks calm.
- **Notes:** 11w / 11w; 3w / 3w. Stuck vs loose jar lid while cooking.

### EA02h (`blocked_progress_and_frustration` | `ravi_muddy_boot` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_block_trail` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Ravi marches toward camp, and thick mud traps his boots every step.
- **C2:** Ravi marches toward camp, and firm gravel carries his boots every step.
- **T1:** Ravi is irritated.
- **T2:** Ravi is unbothered.
- **Notes:** 12w / 12w; 3w / 3w. Mud trapping vs firm gravel carrying boots.

### EA02i (`blocked_progress_and_frustration` | `owen_printer_jam` | `outcome_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA02a`)
- **C1:** Owen rushed to print his report, and the printer jammed every page.
- **C2:** Owen rushed to print his report, and the printer printed every page.
- **T1:** Owen grew frustrated.
- **T2:** Owen stayed calm.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of EA02a updating both contexts and targets.

### EA02j (`blocked_progress_and_frustration` | `priya_essay_noise` | `outcome_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EA02b`)
- **C1:** Loud noise stalls every line as Priya tries to finish her essay.
- **C2:** Steady quiet helps every line as Priya tries to finish her essay.
- **T1:** Priya is annoyed.
- **T2:** Priya is satisfied.
- **Notes:** 12w / 12w; 3w / 3w. Matched clause-order control of EA02b preserving exact word bags.

### EA02k (`blocked_progress_and_frustration` | `amina_zipper_stuck` | `outcome_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=EA02c`)
- **C1:** Amina hurries to dress, and her coat zipper snags over and over.
- **C2:** Amina hurries to dress, and her coat zipper glides straight up easily.
- **T1:** Amina is not composed.
- **T2:** Amina is not exasperated.
- **Notes:** 12w / 12w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA02l (`blocked_progress_and_frustration` | `ali_traffic_gridlock` | `outcome_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA02d`)
- **C1:** While rushing to a clinic visit, Ali watches every street light turn red.
- **C2:** While rushing to a clinic visit, Ali watches every street light stay green.
- **T1:** Ali grows irritated.
- **T2:** Ali stays at ease.
- **Notes:** 13w / 13w; 3w / 4w. Matched synonym-predicate control replacing hurrying with rushing.

---

### Sub-scenario 1.3: `reverse_goal_from_emotion` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Holding the exact same event fixed, observing pleased/glad vs. disappointed/frustrated diagnoses what the agent wanted or valued.*
*Explicit conditions: Identical event across C1 and C2; zero word-overlap shortcuts.*
*Required background: Positive vs. negative goal-based emotions reflect alignment vs. mismatch with the agent's prior goal.*
*Strongest alternative: Assuming everyone shares default goals (e.g., sun, attending meetings); defeated by reversed-goal targets.*
*Expected invariant: Past tense, synonym predicates, clause reordering, and irrelevant details preserve reverse goal diagnoses.*

### EA03a (`reverse_goal_from_emotion` | `ben_rain_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_goal_weather` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA01a` | `setting=outdoor_nature`)
- **C1:** Heavy clouds pour down all morning, and Ben feels glad.
- **C2:** Heavy clouds pour down all morning, and Ben feels disappointed.
- **T1:** Ben hoped for rain.
- **T2:** Ben hoped for sun.
- **Notes:** 10w / 10w; 4w / 4w. Reverse weather goal diagnosis matching EA01a; parent for EA03i.

### EA03b (`reverse_goal_from_emotion` | `rosa_bakery_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_goal_shop` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA01b` | `setting=shop_cafe`)
- **C1:** One fresh rye loaf remains at closing, and Rosa looks delighted.
- **C2:** One fresh rye loaf remains at closing, and Rosa looks let down.
- **T1:** Rosa wanted to buy dinner bread.
- **T2:** Rosa wanted the shelf cleared early.
- **Notes:** 11w / 12w; 6w / 6w. Reverse bakery goal diagnosis matching EA01b.

### EA03c (`reverse_goal_from_emotion` | `nora_meeting_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_goal_meeting` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA01c` | `setting=workplace`)
- **C1:** The Friday meeting gets canceled abruptly, and Nora looks pleased.
- **C2:** The Friday meeting gets canceled abruptly, and Nora looks let down.
- **T1:** Nora wanted to skip the meeting.
- **T2:** Nora wanted to attend the meeting.
- **Notes:** 10w / 11w; 6w / 6w. Reverse meeting goal diagnosis matching EA01c; parent for EA03j.

### EA03d (`reverse_goal_from_emotion` | `owen_printer_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_block_printer` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA02a` | `setting=workplace`)
- **C1:** The office printer jams repeatedly, and Owen grows exasperated.
- **C2:** The office printer jams repeatedly, and Owen stays unbothered.
- **T1:** Owen needed pages printed fast.
- **T2:** Owen had no urgent printing.
- **Notes:** 9w / 9w; 5w / 5w. Reverse printer urgency diagnosis matching EA02a.

### EA03e (`reverse_goal_from_emotion` | `leo_bus_delayed_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_goal_delay` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** The noon bus runs twenty minutes late, and Leo looks thrilled.
- **C2:** The noon bus runs twenty minutes late, and Leo looks dismayed.
- **T1:** Leo needed more time beforehand.
- **T2:** Leo needed to leave earlier.
- **Notes:** 11w / 11w; 5w / 5w. Reverse transit delay goal diagnosis; parent for EA03k.

### EA03f (`reverse_goal_from_emotion` | `mia_game_snow_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_goal_snow` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Heavy snow cancels the outdoor match, and Mia looks cheerful.
- **C2:** Heavy snow cancels the outdoor match, and Mia looks downcast.
- **T1:** Mia hoped to skip playing.
- **T2:** Mia hoped to play today.
- **Notes:** 10w / 10w; 5w / 5w. Reverse canceled match goal diagnosis; parent for EA03l.

### EA03g (`reverse_goal_from_emotion` | `clara_class_ends_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_goal_class` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** The afternoon lecture finishes early, and Clara looks pleased.
- **C2:** The afternoon lecture finishes early, and Clara looks disappointed.
- **T1:** Clara hoped to leave sooner.
- **T2:** Clara hoped to hear more.
- **Notes:** 9w / 9w; 5w / 5w. Reverse lecture length goal diagnosis.

### EA03h (`reverse_goal_from_emotion` | `omar_guests_leave_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_goal_guests` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Dinner guests head home early, and Omar looks delighted.
- **C2:** Dinner guests head home early, and Omar looks disheartened.
- **T1:** Omar wanted a quiet evening.
- **T2:** Omar wanted a longer visit.
- **Notes:** 9w / 9w; 5w / 5w. Reverse early departure goal diagnosis.

### EA03i (`reverse_goal_from_emotion` | `ben_rain_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=EA03a`)
- **C1:** Heavy clouds poured down all morning, and Ben felt glad.
- **C2:** Heavy clouds poured down all morning, and Ben felt disappointed.
- **T1:** Ben had hoped for rain.
- **T2:** Ben had hoped for sun.
- **Notes:** 10w / 10w; 5w / 5w. Matched past-tense control of EA03a updating both contexts and targets.

### EA03j (`reverse_goal_from_emotion` | `nora_meeting_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=EA03c`)
- **C1:** Nora looks pleased, and the Friday meeting gets canceled abruptly.
- **C2:** Nora looks let down, and the Friday meeting gets canceled abruptly.
- **T1:** Nora wanted to skip the meeting.
- **T2:** Nora wanted to attend the meeting.
- **Notes:** 10w / 11w; 6w / 6w. Matched clause-order control of EA03c preserving exact word bags.

### EA03k (`reverse_goal_from_emotion` | `leo_bus_delayed_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA03e`)
- **C1:** The noon bus runs twenty minutes late, and Leo seems thrilled.
- **C2:** The noon bus runs twenty minutes late, and Leo seems dismayed.
- **T1:** Leo needed more time beforehand.
- **T2:** Leo needed to leave earlier.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing looks with seems.

### EA03l (`reverse_goal_from_emotion` | `mia_game_snow_reverse` | `emotion_swap__goal_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA03f`)
- **C1:** Heavy snow cancels the Saturday outdoor match, and Mia looks cheerful.
- **C2:** Heavy snow cancels the Saturday outdoor match, and Mia looks downcast.
- **T1:** Mia hoped to skip playing.
- **T2:** Mia hoped to play today.
- **Notes:** 11w / 11w; 5w / 5w. Matched irrelevant-change control adding Saturday detail.

---

## Skill 2: `expectation_and_surprise` (`EA04a–EA06l`, 3 sub-scenarios, 36 pairs)

*Plain definition: Tests how expectation mismatch produces surprise/astonishment/startle across neutral, pleasant, and unpleasant events (using varied expectation and surprise verbs), plus reverse expectation diagnosis.*

### Sub-scenario 2.1: `neutral_expectation_violation` (12 pairs: 8 core + 4 ctrl)
*Plain goal: A neutral everyday event surprises whoever anticipated something different and leaves whoever anticipated it unfazed/composed.*
*Explicit conditions: Neutral outcomes with no strong good/bad valence; expectation verbs vary across `assumed`, `figured`, `counted on`, `predicted`, `anticipated`, `expected`, `was sure`.*
*Required background: Surprise stems from mismatch between prior expectation and observed outcome.*
*Strongest alternative: First-mentioned-agent or sentiment shortcut; defeated by two-agent word-bag swaps and neutral outcomes.*
*Expected invariant: Mention-order swaps, past tense, clause reordering, and target synonyms preserve surprise judgments.*

### EA04a (`neutral_expectation_violation` | `maya_leo_thermos` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_exp_thermos` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA06a` | `setting=household`)
- **C1:** Maya assumed tea filled the thermos, while Leo figured soup did. Then soup poured out.
- **C2:** Leo assumed tea filled the thermos, while Maya figured soup did. Then soup poured out.
- **T1:** Maya looks surprised.
- **T2:** Leo looks surprised.
- **Notes:** 15w / 15w; 3w / 3w. Two-agent thermos swap with varied verbs; forward match for EA06a and parent for EA04i.

### EA04b (`neutral_expectation_violation` | `sam_bus_early` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_bus` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Sam counted on the bus arriving late, and it pulls up early.
- **C2:** Sam counted on the bus arriving early, and it pulls up early.
- **T1:** Sam is startled.
- **T2:** Sam is unfazed.
- **Notes:** 12w / 12w; 3w / 3w. Early bus surprises vs matches expectation; parent for EA04j.

### EA04c (`neutral_expectation_violation` | `rosa_blue_wall_paint` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_paint` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Rosa predicted the lobby wall would stay beige, yet it looks green.
- **C2:** Rosa predicted the lobby wall would turn green, and it looks green.
- **T1:** Rosa looks taken aback.
- **T2:** Rosa looks unmoved.
- **Notes:** 12w / 12w; 4w / 3w. Green lobby wall violates vs matches prediction.

### EA04d (`neutral_expectation_violation` | `jude_kate_lunch_menu` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_exp_menu` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Jude anticipated pasta at noon, while Kate expected rice. Then rice arrived.
- **C2:** Kate anticipated pasta at noon, while Jude expected rice. Then rice arrived.
- **T1:** Jude is amazed.
- **T2:** Kate is amazed.
- **Notes:** 12w / 12w; 3w / 3w. Two-agent cafe lunch swap; parent for EA04k.

### EA04e (`neutral_expectation_violation` | `owen_class_guest` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_guest` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Owen was sure the history teacher would speak, yet a visitor enters.
- **C2:** Owen was sure a guest visitor would speak, and a visitor enters.
- **T1:** Owen appears astonished.
- **T2:** Owen appears composed.
- **Notes:** 12w / 12w; 3w / 3w. Unexpected vs expected classroom guest speaker.

### EA04f (`neutral_expectation_violation` | `hana_court_surface` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_court` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Hana figured the match would play indoors, yet crews set nets outdoors.
- **C2:** Hana figured the match would play outdoors, and crews set nets outdoors.
- **T1:** Hana feels stunned.
- **T2:** Hana feels unshaken.
- **Notes:** 12w / 12w; 3w / 3w. Outdoor vs expected indoor court setup; parent for EA04l.

### EA04g (`neutral_expectation_violation` | `eli_zara_parcel` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_exp_parcel` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Eli guessed books filled the parcel, while Zara predicted shoes. Then shoes appeared.
- **C2:** Zara guessed books filled the parcel, while Eli predicted shoes. Then shoes appeared.
- **T1:** Eli looks startled.
- **T2:** Zara looks startled.
- **Notes:** 13w / 13w; 3w / 3w. Two-agent parcel contents swap.

### EA04h (`neutral_expectation_violation` | `ravi_trail_turn` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_trail` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** After anticipating a dry dirt trail, Ravi finds gravel covers every mile.
- **C2:** After anticipating a wide gravel trail, Ravi finds gravel covers every mile.
- **T1:** Ravi is surprised.
- **T2:** Ravi is unsurprised.
- **Notes:** 12w / 12w; 3w / 3w. Gravel trail vs expected dirt trail.

### EA04i (`neutral_expectation_violation` | `maya_leo_thermos` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=EA04a`)
- **C1:** Leo figured soup did, while Maya assumed tea filled the thermos. Then soup poured out.
- **C2:** Maya figured soup did, while Leo assumed tea filled the thermos. Then soup poured out.
- **T1:** Maya looks surprised.
- **T2:** Leo looks surprised.
- **Notes:** 15w / 15w; 3w / 3w. Matched mention-order control of EA04a preserving exact word bags.

### EA04j (`neutral_expectation_violation` | `sam_bus_early` | `expectation_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA04b`)
- **C1:** Sam counted on the bus arriving late, and it pulled up early.
- **C2:** Sam counted on the bus arriving early, and it pulled up early.
- **T1:** Sam was startled.
- **T2:** Sam was unfazed.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of EA04b updating both contexts and targets.

### EA04k (`neutral_expectation_violation` | `jude_kate_lunch_menu` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EA04d`)
- **C1:** Jude anticipated pasta at noon, while Kate expected rice. Then rice arrived.
- **C2:** Kate anticipated pasta at noon, while Jude expected rice. Then rice arrived.
- **T1:** Jude looks astonished.
- **T2:** Kate looks astonished.
- **Notes:** 12w / 12w; 3w / 3w. Matched target-synonym control replacing amazed with astonished.

### EA04l (`neutral_expectation_violation` | `hana_court_surface` | `expectation_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA04f`)
- **C1:** Hana figured the match would play indoors, yet crews set blue nets outdoors.
- **C2:** Hana figured the match would play outdoors, and crews set blue nets outdoors.
- **T1:** Hana feels stunned.
- **T2:** Hana feels unshaken.
- **Notes:** 13w / 13w; 3w / 3w. Matched irrelevant-change control adding blue net detail.

---

### Sub-scenario 2.2: `pleasant_and_unpleasant_surprise` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Surprise occurs equally for positive and negative outcomes when they contradict prior expectations, never merely because an event is good or bad.*
*Explicit conditions: 4 pleasant outcomes + 4 unpleasant outcomes, each fixed across C1 and C2 while prior expectation varies.*
*Required background: Expectancy violation determines surprise orthogonally to outcome desirability.*
*Strongest alternative: Equating surprise with only good news or only bad news.*
*Expected invariant: Past tense, clause reordering, target negation, and synonym predicates preserve surprise judgments.*

### EA05a (`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_grade` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA06b` | `setting=school_study`)
- **C1:** Clara figured on a low quiz grade, yet she finishes top in class.
- **C2:** Clara figured on a top quiz grade, and she finishes top in class.
- **T1:** Clara is astonished.
- **T2:** Clara is unsurprised.
- **Notes:** 13w / 13w; 3w / 3w. Pleasant surprise on top quiz grade; forward match for EA06b and parent for EA05i.

### EA05b (`pleasant_and_unpleasant_surprise` | `ali_court_loss` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_loss` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA06c` | `setting=sport_recreation`)
- **C1:** Ali counted on an easy win today, yet his team loses badly.
- **C2:** Ali counted on a tough loss today, and his team loses badly.
- **T1:** Ali looks stunned.
- **T2:** Ali looks unsurprised.
- **Notes:** 12w / 12w; 3w / 3w. Unpleasant surprise on court loss; forward match for EA06c and parent for EA05j.

### EA05c (`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_bonus` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Omar assumed his paycheck would stay plain, yet a huge bonus appears.
- **C2:** Omar assumed his paycheck would hold a bonus, and a bonus appears.
- **T1:** Omar is amazed.
- **T2:** Omar is composed.
- **Notes:** 12w / 12w; 3w / 3w. Pleasant surprise on paycheck bonus; parent for EA05k.

### EA05d (`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_closed` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Priya was sure her favorite bakery stood open, yet locked shutters greet her.
- **C2:** Priya was sure her favorite bakery stood closed, and locked shutters greet her.
- **T1:** Priya looks taken aback.
- **T2:** Priya looks unfazed.
- **Notes:** 13w / 13w; 4w / 3w. Unpleasant surprise at locked bakery; parent for EA05l.

### EA05e (`pleasant_and_unpleasant_surprise` | `leo_hike_sunshine` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_sun` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** After predicting harsh rain on the ridge, Leo finds bright sun warms the trail.
- **C2:** After predicting bright sun on the ridge, Leo finds bright sun warms the trail.
- **T1:** Leo grows surprised.
- **T2:** Leo stays unmoved.
- **Notes:** 14w / 14w; 3w / 3w. Pleasant surprise on sunny hike.

### EA05f (`pleasant_and_unpleasant_surprise` | `mia_train_delayed` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_delay` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** After anticipating a smooth punctual ride, Mia sees the board post a massive delay.
- **C2:** After anticipating a long evening delay, Mia sees the board post a massive delay.
- **T1:** Mia looks startled.
- **T2:** Mia looks unshaken.
- **Notes:** 14w / 14w; 3w / 3w. Unpleasant surprise on posted train delay.

### EA05g (`pleasant_and_unpleasant_surprise` | `nora_raffle_win` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_raffle` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Nora expected her ticket to lose completely, yet her name wins first prize.
- **C2:** Nora expected her ticket to win easily, and her name wins first prize.
- **T1:** Nora is stunned.
- **T2:** Nora is unsurprised.
- **Notes:** 13w / 13w; 3w / 3w. Pleasant surprise on raffle win.

### EA05h (`pleasant_and_unpleasant_surprise` | `ben_pie_burnt` | `expectation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_exp_pie` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben expected a golden crisp crust, yet black smoke pours off the pie.
- **C2:** Ben expected a burnt ruined crust, and black smoke pours off the pie.
- **T1:** Ben feels astonished.
- **T2:** Ben feels unmoved.
- **Notes:** 13w / 13w; 3w / 3w. Unpleasant surprise on burnt pie.

### EA05i (`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | `expectation_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA05a`)
- **C1:** Clara figured on a low quiz grade, yet she finished top in class.
- **C2:** Clara figured on a top quiz grade, and she finished top in class.
- **T1:** Clara was astonished.
- **T2:** Clara was unsurprised.
- **Notes:** 13w / 13w; 3w / 3w. Matched past-tense control of EA05a updating both contexts and targets.

### EA05j (`pleasant_and_unpleasant_surprise` | `ali_court_loss` | `expectation_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=EA05b`)
- **C1:** Ali counted on an easy win today, yet his team loses badly.
- **C2:** Ali counted on a tough loss today, and his team loses badly.
- **T1:** Ali is not unsurprised.
- **T2:** Ali is not stunned.
- **Notes:** 12w / 12w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA05k (`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | `expectation_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA05c`)
- **C1:** Omar believed his paycheck would stay plain, yet a huge bonus appears.
- **C2:** Omar believed his paycheck would hold a bonus, and a bonus appears.
- **T1:** Omar is amazed.
- **T2:** Omar is composed.
- **Notes:** 12w / 12w; 3w / 3w. Matched synonym-predicate control replacing assumed with believed.

### EA05l (`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | `expectation_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=weather_detail` | `matched=EA05d`)
- **C1:** Under pale clouds, Priya was sure her favorite bakery stood open, yet locked shutters greet her.
- **C2:** Under pale clouds, Priya was sure her favorite bakery stood closed, and locked shutters greet her.
- **T1:** Priya looks taken aback.
- **T2:** Priya looks unfazed.
- **Notes:** 16w / 16w; 4w / 3w. Matched irrelevant-change control adding pale clouds.

---

### Sub-scenario 2.3: `reverse_expectation_from_surprise` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given a fixed outcome, observing astonishment vs. calm composure diagnoses what the agent originally anticipated.*
*Explicit conditions: Identical event across C1 and C2; zero word-overlap shortcuts; mix two-agent swaps and single-agent contrasts.*
*Required background: Surprise signals discrepancy with prior expectation.*
*Strongest alternative: Assuming everyone expects positive news; defeated by fixed outcomes across good, bad, and neutral events.*
*Expected invariant: Mention-order swaps, past tense, clause reordering, and synonym predicates preserve reverse expectation diagnoses.*

### EA06a (`reverse_expectation_from_surprise` | `maya_leo_thermos_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_exp_thermos` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA04a` | `setting=household`)
- **C1:** Soup pours from the thermos; Maya stays unfazed while Leo looks startled.
- **C2:** Soup pours from the thermos; Leo stays unfazed while Maya looks startled.
- **T1:** Maya figured soup sat inside.
- **T2:** Leo figured soup sat inside.
- **Notes:** 12w / 12w; 5w / 5w. Two-agent reverse thermos expectation; matches EA04a and parent for EA06i.

### EA06b (`reverse_expectation_from_surprise` | `clara_grade_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_exp_grade` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA05a` | `setting=school_study`)
- **C1:** Clara's quiz comes back with full marks, and she looks astonished.
- **C2:** Clara's quiz comes back with full marks, and she looks unsurprised.
- **T1:** Clara predicted a low score.
- **T2:** Clara predicted a high score.
- **Notes:** 11w / 11w; 5w / 5w. Reverse quiz expectation diagnosis matching EA05a; parent for EA06j.

### EA06c (`reverse_expectation_from_surprise` | `ali_loss_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_exp_loss` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA05b` | `setting=sport_recreation`)
- **C1:** Ali's team loses by twenty points, and he looks stunned.
- **C2:** Ali's team loses by twenty points, and he looks unmoved.
- **T1:** Ali counted on winning easily.
- **T2:** Ali counted on falling short.
- **Notes:** 10w / 10w; 5w / 5w. Reverse game loss expectation diagnosis matching EA05b.

### EA06d (`reverse_expectation_from_surprise` | `sam_train_early_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_exp_bus` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** The bus pulls in ten minutes early, and Sam looks amazed.
- **C2:** The bus pulls in ten minutes early, and Sam looks composed.
- **T1:** Sam assumed it ran late.
- **T2:** Sam assumed it ran early.
- **Notes:** 11w / 11w; 5w / 5w. Reverse bus arrival expectation diagnosis; parent for EA06k.

### EA06e (`reverse_expectation_from_surprise` | `jude_kate_menu_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_exp_menu` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Lunch plates hold rice; Jude appears taken aback while Kate appears unshaken.
- **C2:** Lunch plates hold rice; Kate appears taken aback while Jude appears unshaken.
- **T1:** Kate anticipated rice at lunch.
- **T2:** Jude anticipated rice at lunch.
- **Notes:** 12w / 12w; 5w / 5w. Two-agent reverse lunch expectation swap.

### EA06f (`reverse_expectation_from_surprise` | `omar_bonus_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_exp_bonus` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** An extra bonus lands in Omar's account, and he looks amazed.
- **C2:** An extra bonus lands in Omar's account, and he looks unfazed.
- **T1:** Omar expected normal base pay.
- **T2:** Omar expected the extra payout.
- **Notes:** 11w / 11w; 5w / 5w. Reverse bonus expectation diagnosis; parent for EA06l.

### EA06g (`reverse_expectation_from_surprise` | `ravi_trail_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_exp_trail` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Smooth gravel lines the mountain path, and Ravi looks startled.
- **C2:** Smooth gravel lines the mountain path, and Ravi looks unsurprised.
- **T1:** Ravi pictured muddy dirt ahead.
- **T2:** Ravi pictured smooth gravel ahead.
- **Notes:** 10w / 10w; 5w / 5w. Reverse trail surface expectation diagnosis.

### EA06h (`reverse_expectation_from_surprise` | `eli_zara_parcel_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_exp_parcel` | `queried_property=expectation` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** The parcel holds running shoes; Eli looks astonished while Zara stays composed.
- **C2:** The parcel holds running shoes; Zara looks astonished while Eli stays composed.
- **T1:** Zara predicted shoes inside.
- **T2:** Eli predicted shoes inside.
- **Notes:** 12w / 12w; 4w / 4w. Two-agent reverse parcel expectation swap.

### EA06i (`reverse_expectation_from_surprise` | `maya_leo_thermos_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=EA06a`)
- **C1:** Soup pours from the thermos; Leo looks startled while Maya stays unfazed.
- **C2:** Soup pours from the thermos; Maya looks startled while Leo stays unfazed.
- **T1:** Maya figured soup sat inside.
- **T2:** Leo figured soup sat inside.
- **Notes:** 12w / 12w; 5w / 5w. Matched mention-order control of EA06a preserving exact word bags.

### EA06j (`reverse_expectation_from_surprise` | `clara_grade_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=EA06b`)
- **C1:** Clara's quiz came back with full marks, and she looked astonished.
- **C2:** Clara's quiz came back with full marks, and she looked unsurprised.
- **T1:** Clara had predicted a low score.
- **T2:** Clara had predicted a high score.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control of EA06b updating both contexts and targets.

### EA06k (`reverse_expectation_from_surprise` | `sam_train_early_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=EA06d`)
- **C1:** Sam looks amazed, and the bus pulls in ten minutes early.
- **C2:** Sam looks composed, and the bus pulls in ten minutes early.
- **T1:** Sam assumed it ran late.
- **T2:** Sam assumed it ran early.
- **Notes:** 11w / 11w; 5w / 5w. Matched clause-order control of EA06d preserving exact word bags.

### EA06l (`reverse_expectation_from_surprise` | `omar_bonus_reverse` | `emotion_swap__expectation_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA06f`)
- **C1:** An extra bonus lands in Omar's account, and he seems amazed.
- **C2:** An extra bonus lands in Omar's account, and he seems unfazed.
- **T1:** Omar expected normal base pay.
- **T2:** Omar expected the extra payout.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing looks with seems.

---

## Skill 3: `threat_fear_and_relief` (`EA07a–EA10l`, 4 sub-scenarios, 48 pairs)

*Plain definition: Tests fear vs. calm across physical and social threats, both complementary designs of relief (varied prior concern with fixed safe outcome, and varied resolution with fixed concern), plus reverse prior-concern diagnosis.*

### Sub-scenario 3.1: `perceived_threat_and_fear` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Imminent physical or social danger triggers fear/alarm/nervousness, whereas clearly harmless situations leave the agent calm/relaxed/at ease.*
*Explicit conditions: 6 physical/environmental threats + 2 social/performance threats; varied synonyms of both fear and calm/relaxed.*
*Required background: Appraisal of imminent harm or social embarrassment drives fear rather than generic novelty.*
*Strongest alternative: Action bias or word-overlap; blocked by tight minimal pairs across matched settings.*
*Expected invariant: Past tense, clause reordering, target negation, and irrelevant details preserve fear judgments.*

### EA07a (`perceived_threat_and_fear` | `hana_snake_vs_hose` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_snake` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** On the dim trail, Hana steps inches from a hissing wild snake.
- **C2:** On the dim trail, Hana steps inches from a coiled garden hose.
- **T1:** Hana feels alarmed.
- **T2:** Hana stays calm.
- **Notes:** 12w / 12w; 3w / 3w. Hissing snake vs coiled garden hose; parent for EA07i.

### EA07b (`perceived_threat_and_fear` | `jude_toaster_sparks` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_fire` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Sharp orange sparks shoot from the kitchen toaster right beside Jude.
- **C2:** Light warm toast pops from the kitchen toaster right beside Jude.
- **T1:** Jude becomes frightened.
- **T2:** Jude remains relaxed.
- **Notes:** 11w / 11w; 3w / 3w. Toaster sparks vs warm toast; parent for EA07j.

### EA07c (`perceived_threat_and_fear` | `ali_stray_dog` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_dog` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** A huge growling stray dog lunges toward Ali in the narrow alley.
- **C2:** A tiny wagging puppy trots toward Ali in the narrow alley.
- **T1:** Ali grows afraid.
- **T2:** Ali stays at ease.
- **Notes:** 12w / 11w; 3w / 4w. Growling stray vs wagging puppy.

### EA07d (`perceived_threat_and_fear` | `kate_cracking_ice` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_ice` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Thin pond ice cracks sharply beneath Kate's skates far from shore.
- **C2:** Solid rink ice holds smoothly beneath Kate's skates near the wall.
- **T1:** Kate is scared.
- **T2:** Kate is composed.
- **Notes:** 11w / 11w; 3w / 3w. Cracking thin ice vs solid rink ice; parent for EA07k.

### EA07e (`perceived_threat_and_fear` | `owen_glass_fall` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_shelf` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A heavy glass shelf cracks loudly directly above Owen's cafe seat.
- **C2:** A sturdy wood shelf rests quietly directly above Owen's cafe seat.
- **T1:** Owen feels uneasy.
- **T2:** Owen feels steady.
- **Notes:** 11w / 11w; 3w / 3w. Cracking glass shelf vs sturdy wood shelf.

### EA07f (`perceived_threat_and_fear` | `rosa_car_swerve` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_car` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** A speeding truck skids sideways across the wet crosswalk near Rosa.
- **C2:** A parked truck sits still beside the dry crosswalk near Rosa.
- **T1:** Rosa looks panicked.
- **T2:** Rosa looks unworried.
- **Notes:** 11w / 11w; 3w / 3w. Skidding vs parked truck near crosswalk.

### EA07g (`perceived_threat_and_fear` | `priya_stage_speech_social` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_social_stage` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Onstage before a packed silent hall, Priya drops her speech cards.
- **C2:** Backstage beside a smiling friend, Priya holds her speech cards.
- **T1:** Priya becomes nervous.
- **T2:** Priya remains calm.
- **Notes:** 11w / 10w; 3w / 3w. Social/performance fear dropping cards onstage vs chatting with friend; parent for EA07l.

### EA07h (`perceived_threat_and_fear` | `amina_boss_review_social` | `threat_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_threat_social_work` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** During a tense firing review with a frowning boss, Amina sits alone.
- **C2:** During a warm coffee chat with a friendly coworker, Amina sits alone.
- **T1:** Amina feels anxious.
- **T2:** Amina feels relaxed.
- **Notes:** 12w / 12w; 3w / 3w. Social evaluation fear vs warm coffee chat.

### EA07i (`perceived_threat_and_fear` | `hana_snake_vs_hose` | `threat_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA07a`)
- **C1:** On the dim trail, Hana stepped inches from a hissing wild snake.
- **C2:** On the dim trail, Hana stepped inches from a coiled garden hose.
- **T1:** Hana felt alarmed.
- **T2:** Hana stayed calm.
- **Notes:** 12w / 12w; 3w / 3w. Matched past-tense control of EA07a updating both contexts and targets.

### EA07j (`perceived_threat_and_fear` | `jude_toaster_sparks` | `threat_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=EA07b`)
- **C1:** Sharp orange sparks shoot from the kitchen toaster right beside Jude.
- **C2:** Light warm toast pops from the kitchen toaster right beside Jude.
- **T1:** Jude is not relaxed.
- **T2:** Jude is not frightened.
- **Notes:** 11w / 11w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA07k (`perceived_threat_and_fear` | `kate_cracking_ice` | `threat_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=EA07d`)
- **C1:** Far from shore, thin pond ice cracks sharply beneath Kate's skates.
- **C2:** Near the wall, solid rink ice holds smoothly beneath Kate's skates.
- **T1:** Kate is scared.
- **T2:** Kate is composed.
- **Notes:** 11w / 11w; 3w / 3w. Matched clause-order control of EA07d preserving exact word bags.

### EA07l (`perceived_threat_and_fear` | `priya_stage_speech_social` | `threat_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=EA07g`)
- **C1:** Onstage in glasses before a packed silent hall, Priya drops her speech cards.
- **C2:** Backstage in glasses beside a smiling friend, Priya holds her speech cards.
- **T1:** Priya becomes nervous.
- **T2:** Priya remains calm.
- **Notes:** 13w / 12w; 3w / 3w. Matched irrelevant-change control adding glasses.

---

### Sub-scenario 3.2: `averted_threat_relief_varied_concern` (12 pairs: 8 core + 4 ctrl)
*Plain goal: With the safe outcome fixed, relief happens specifically for the agent who had been worried beforehand (agreed two-agent period pattern).*
*Explicit conditions: Exact word-bag swaps using a crisp period after `not`; varies concern and relief synonyms across scenes.*
*Required background: Relief requires prior perceived threat or worry, not merely a safe outcome.*
*Strongest alternative: Mapping every safe outcome to relief for anyone present.*
*Expected invariant: Mention-order swaps, past-tense/present-tense shifts, target synonyms, and irrelevant details preserve relief attribution.*

### EA08a (`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_dog` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA10a` | `setting=household`)
- **C1:** Maya was worried about the dog, while Leo was not. Then it returned.
- **C2:** Leo was worried about the dog, while Maya was not. Then it returned.
- **T1:** Maya felt relieved.
- **T2:** Leo felt relieved.
- **Notes:** 13w / 13w; 3w / 3w. Agreed two-agent dog relief pattern; forward match for EA10a and parent for EA08i.

### EA08b (`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_train` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA10b` | `setting=street_transit`)
- **C1:** Nora felt anxious about the missed train, while Sam did not. Then it waited.
- **C2:** Sam felt anxious about the missed train, while Nora did not. Then it waited.
- **T1:** Nora felt relieved.
- **T2:** Sam felt relieved.
- **Notes:** 14w / 14w; 3w / 3w. Two-agent missed train relief swap; forward match for EA10b and parent for EA08j.

### EA08c (`averted_threat_relief_varied_concern` | `ravi_kate_badge_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_badge` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA10c` | `setting=workplace`)
- **C1:** Ravi grew uneasy about the missing badge, while Kate did not. Then it appeared.
- **C2:** Kate grew uneasy about the missing badge, while Ravi did not. Then it appeared.
- **T1:** Ravi breathed easier.
- **T2:** Kate breathed easier.
- **Notes:** 14w / 14w; 3w / 3w. Two-agent missing badge relief swap; forward match for EA10c.

### EA08d (`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_storm` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara feared the approaching hail storm, while Eli did not. Then it cleared.
- **C2:** Eli feared the approaching hail storm, while Zara did not. Then it cleared.
- **T1:** Zara felt reassured.
- **T2:** Eli felt reassured.
- **Notes:** 13w / 13w; 3w / 3w. Two-agent passing storm relief swap; parent for EA08k.

### EA08e (`averted_threat_relief_varied_concern` | `clara_ben_exam_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_exam` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara felt nervous about the exam grade, while Ben did not. Then grades posted.
- **C2:** Ben felt nervous about the exam grade, while Clara did not. Then grades posted.
- **T1:** Clara relaxed at last.
- **T2:** Ben relaxed at last.
- **Notes:** 14w / 14w; 4w / 4w. Two-agent exam pass relief swap with exact word bag.

### EA08f (`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_wallet` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hana was scared the wallet was lost, while Omar was not. Then someone returned it.
- **C2:** Omar was scared the wallet was lost, while Hana was not. Then someone returned it.
- **T1:** Hana felt at ease.
- **T2:** Omar felt at ease.
- **Notes:** 15w / 15w; 4w / 4w. Two-agent wallet returned relief swap; parent for EA08l.

### EA08g (`averted_threat_relief_varied_concern` | `mia_jude_bike_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_bike` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Mia grew tense over the cracked bike, while Jude did not. Then tests passed.
- **C2:** Jude grew tense over the cracked bike, while Mia did not. Then tests passed.
- **T1:** Mia calmed down.
- **T2:** Jude calmed down.
- **Notes:** 14w / 14w; 3w / 3w. Two-agent bike safety check relief swap.

### EA08h (`averted_threat_relief_varied_concern` | `amina_owen_power_relief` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=ea_relief_power` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Amina stayed uneasy during the dark outage, while Owen did not. Then lights returned.
- **C2:** Owen stayed uneasy during the dark outage, while Amina did not. Then lights returned.
- **T1:** Amina felt relieved.
- **T2:** Owen felt relieved.
- **Notes:** 14w / 14w; 3w / 3w. Two-agent power restored relief swap.

### EA08i (`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=EA08a`)
- **C1:** Leo was not, while Maya was worried about the dog. Then it returned.
- **C2:** Maya was not, while Leo was worried about the dog. Then it returned.
- **T1:** Maya felt relieved.
- **T2:** Leo felt relieved.
- **Notes:** 13w / 13w; 3w / 3w. Matched mention-order control of EA08a preserving exact word bags.

### EA08j (`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EA08b`)
- **C1:** Nora felt anxious about the missed train, while Sam did not. Then it waited.
- **C2:** Sam felt anxious about the missed train, while Nora did not. Then it waited.
- **T1:** Nora breathed easier.
- **T2:** Sam breathed easier.
- **Notes:** 14w / 14w; 3w / 3w. Matched target-synonym control replacing felt relieved with breathed easier.

### EA08k (`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA08d`)
- **C1:** Zara feared the dark approaching hail storm, while Eli did not. Then it cleared.
- **C2:** Eli feared the dark approaching hail storm, while Zara did not. Then it cleared.
- **T1:** Zara felt reassured.
- **T2:** Eli felt reassured.
- **Notes:** 14w / 14w; 3w / 3w. Matched irrelevant-change control adding dark storm detail.

### EA08l (`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA08f`)
- **C1:** Hana was afraid the wallet was lost, while Omar was not. Then someone returned it.
- **C2:** Omar was afraid the wallet was lost, while Hana was not. Then someone returned it.
- **T1:** Hana felt at ease.
- **T2:** Omar felt at ease.
- **Notes:** 15w / 15w; 4w / 4w. Matched synonym-predicate control replacing scared with afraid.

---

### Sub-scenario 3.3: `averted_threat_relief_varied_resolution` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Holding a single agent's prior concern fixed, ending the threat yields relief while prolonging or confirming it keeps the agent anxious/uneasy/worried.*
*Explicit conditions: Single focal agent; prior fear/worry stated identically in both contexts.*
*Required background: Relief occurs only when the feared threat is averted or resolved.*
*Strongest alternative: Generic calm mapping; balanced across varied fear/relief synonyms and settings.*
*Expected invariant: Past tense, synonym predicates, target synonyms, and irrelevant details preserve threat-resolution judgments.*

### EA09a (`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_wallet` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA10d` | `setting=workplace`)
- **C1:** Ravi worried his wallet was stolen, until a clerk returned it intact.
- **C2:** Ravi worried his wallet was stolen, while the desk reported it missing.
- **T1:** Ravi felt relieved.
- **T2:** Ravi felt anxious.
- **Notes:** 12w / 12w; 3w / 3w. Wallet returned vs missing; forward match for EA10d and parent for EA09i.

### EA09b (`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_hail` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA10e` | `setting=outdoor_nature`)
- **C1:** Zara feared hail would crush her garden, then clouds drifted away harmlessly.
- **C2:** Zara feared hail would crush her garden, then clouds dropped heavy hail.
- **T1:** Zara breathed easier.
- **T2:** Zara remained uneasy.
- **Notes:** 12w / 12w; 3w / 3w. Passing vs hitting hailstorm; forward match for EA10e and parent for EA09j.

### EA09c (`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_dog` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ben feared his dog slipped out, until it trotted onto the porch.
- **C2:** Ben feared his dog slipped out, while every street turned up empty.
- **T1:** Ben felt reassured.
- **T2:** Ben stayed worried.
- **Notes:** 12w / 12w; 3w / 3w. Dog returns vs still missing; parent for EA09k.

### EA09d (`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_phone` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Priya panicked her train ticket vanished, until she pulled it from her pocket.
- **C2:** Priya panicked her train ticket vanished, while every coat pocket held empty air.
- **T1:** Priya relaxed at last.
- **T2:** Priya remained tense.
- **Notes:** 13w / 13w; 4w / 3w. Found vs missing train ticket; parent for EA09l.

### EA09e (`averted_threat_relief_varied_resolution` | `amina_exam_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_exam` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Until scores showed a clear pass, Amina dreaded failing her math exam.
- **C2:** While scores remained delayed overnight, Amina dreaded failing her math exam.
- **T1:** Amina felt at ease.
- **T2:** Amina stayed nervous.
- **Notes:** 12w / 11w; 4w / 3w. Exam passed vs still delayed.

### EA09f (`averted_threat_relief_varied_resolution` | `kate_cup_drop_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_mug` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Until a helper caught the tray steady, Kate worried it would crash.
- **C2:** While the tray tilted dangerously toward tile, Kate worried it would crash.
- **T1:** Kate felt relieved.
- **T2:** Kate stayed alarmed.
- **Notes:** 12w / 12w; 3w / 3w. Caught vs still tilting tray.

### EA09g (`averted_threat_relief_varied_resolution` | `kenji_ankle_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_ankle` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Until scans confirmed a mild sprain, Kenji worried his twisted ankle fractured.
- **C2:** While doctors waited for more scans, Kenji worried his twisted ankle fractured.
- **T1:** Kenji breathed easier.
- **T2:** Kenji stayed anxious.
- **Notes:** 12w / 12w; 3w / 3w. Cleared scan vs pending scan on ankle.

### EA09h (`averted_threat_relief_varied_resolution` | `maya_smoke_resolution` | `outcome_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=ea_res_smoke` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Until burnt toast explained the smoke, Maya feared the kitchen alarm meant fire.
- **C2:** While dark smoke thickened rapidly, Maya feared the kitchen alarm meant fire.
- **T1:** Maya calmed down.
- **T2:** Maya stayed frightened.
- **Notes:** 13w / 12w; 3w / 3w. Harmless toast vs thickening smoke after alarm.

### EA09i (`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | `outcome_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EA09a`)
- **C1:** Ravi worried his wallet was stolen, until a clerk returned it intact.
- **C2:** Ravi worried his wallet was stolen, while the desk reported it missing.
- **T1:** Ravi felt reassured.
- **T2:** Ravi remained uneasy.
- **Notes:** 12w / 12w; 3w / 3w. Matched target-synonym control replacing relieved/anxious.

### EA09j (`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | `outcome_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA09b`)
- **C1:** Zara dreaded hail would crush her garden, then clouds drifted away harmlessly.
- **C2:** Zara dreaded hail would crush her garden, then clouds dropped heavy hail.
- **T1:** Zara breathed easier.
- **T2:** Zara remained uneasy.
- **Notes:** 12w / 12w; 3w / 3w. Matched synonym-predicate control replacing feared with dreaded.

### EA09k (`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | `outcome_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA09c`)
- **C1:** Ben had feared his dog slipped out, until it trotted onto the porch.
- **C2:** Ben had feared his dog slipped out, while every street turned up empty.
- **T1:** Ben felt deeply reassured.
- **T2:** Ben stayed deeply worried.
- **Notes:** 13w / 13w; 4w / 4w. Matched tense-shifted control updating both contexts and targets.

### EA09l (`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | `outcome_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA09d`)
- **C1:** Priya panicked her blue train ticket vanished, until she pulled it from her pocket.
- **C2:** Priya panicked her blue train ticket vanished, while every coat pocket held empty air.
- **T1:** Priya relaxed at last.
- **T2:** Priya remained tense.
- **Notes:** 14w / 14w; 4w / 3w. Matched irrelevant-change control adding blue ticket detail.

---

### Sub-scenario 3.4: `reverse_prior_concern_from_relief` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given a safe outcome, observing who feels relieved vs. unfazed diagnoses who had been worried beforehand.*
*Explicit conditions: Exact two-agent word-bag swaps with varied relief and prior-concern synonyms; zero word-overlap shortcuts.*
*Required background: Relief presupposes prior concern or fear that the safe outcome resolves.*
*Strongest alternative: Guessing both agents worried equally whenever something good happens.*
*Expected invariant: Mention-order swaps, past tense, target synonyms, and irrelevant details preserve reverse concern diagnoses.*

### EA10a (`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_relief_dog` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA08a` | `setting=household`)
- **C1:** The dog returned safely; Maya felt relieved while Leo stayed unfazed.
- **C2:** The dog returned safely; Leo felt relieved while Maya stayed unfazed.
- **T1:** Maya had worried about the dog.
- **T2:** Leo had worried about the dog.
- **Notes:** 11w / 11w; 6w / 6w. Reverse dog relief concern swap; matches EA08a and parent for EA10i.

### EA10b (`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_relief_train` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA08b` | `setting=street_transit`)
- **C1:** The train waited on track; Nora breathed easier while Sam stayed unbothered.
- **C2:** The train waited on track; Sam breathed easier while Nora stayed unbothered.
- **T1:** Nora had felt anxious about the train.
- **T2:** Sam had felt anxious about the train.
- **Notes:** 12w / 12w; 7w / 7w. Reverse train relief concern swap; matches EA08b and parent for EA10j.

### EA10c (`reverse_prior_concern_from_relief` | `ravi_kate_badge_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_relief_badge` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=EA08c` | `setting=workplace`)
- **C1:** A clerk returned the badge intact; Ravi felt reassured while Kate stayed unfazed.
- **C2:** A clerk returned the badge intact; Kate felt reassured while Ravi stayed unfazed.
- **T1:** Ravi had feared losing the badge.
- **T2:** Kate had feared losing the badge.
- **Notes:** 13w / 13w; 6w / 6w. Reverse badge relief concern swap; matches EA08c.

### EA10d (`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | `emotion_swap__concern_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_res_wallet` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA09a` | `setting=workplace`)
- **C1:** The desk returned the misplaced wallet safely, and Ravi breathed easier.
- **C2:** The desk returned the misplaced wallet safely, and Ravi stayed unmoved.
- **T1:** Ravi had feared theft earlier.
- **T2:** Ravi had felt sure earlier.
- **Notes:** 11w / 11w; 5w / 5w. Reverse single-agent wallet concern diagnosis matching EA09a; parent for EA10k.

### EA10e (`reverse_prior_concern_from_relief` | `zara_hail_reverse` | `emotion_swap__concern_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=ea_res_hail` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=EA09b` | `setting=outdoor_nature`)
- **C1:** Storm clouds drifted harmlessly past the yard, and Zara relaxed at last.
- **C2:** Storm clouds drifted harmlessly past the yard, and Zara stayed unbothered.
- **T1:** Zara had dreaded crop damage.
- **T2:** Zara had felt completely safe.
- **Notes:** 12w / 11w; 5w / 5w. Reverse single-agent storm concern diagnosis matching EA09b; parent for EA10l.

### EA10f (`reverse_prior_concern_from_relief` | `clara_ben_exam_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_relief_exam` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Exam scores posted high; Clara felt relieved while Ben remained composed.
- **C2:** Exam scores posted high; Ben felt relieved while Clara remained composed.
- **T1:** Clara had been nervous earlier.
- **T2:** Ben had been nervous earlier.
- **Notes:** 11w / 11w; 5w / 5w. Two-agent reverse exam concern swap.

### EA10g (`reverse_prior_concern_from_relief` | `hana_omar_tray_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_relief_wallet` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** The wallet appeared safely under a booth; Hana calmed down while Omar stayed unfazed.
- **C2:** The wallet appeared safely under a booth; Omar calmed down while Hana stayed unfazed.
- **T1:** Hana had grown uneasy earlier.
- **T2:** Omar had grown uneasy earlier.
- **Notes:** 14w / 14w; 5w / 5w. Two-agent reverse wallet concern swap.

### EA10h (`reverse_prior_concern_from_relief` | `mia_jude_bike_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `regularity_id=ea_relief_bike` | `queried_property=prior_concern` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Safety checks cleared the bike; Mia felt at ease while Jude stayed unmoved.
- **C2:** Safety checks cleared the bike; Jude felt at ease while Mia stayed unmoved.
- **T1:** Mia had felt tense earlier.
- **T2:** Jude had felt tense earlier.
- **Notes:** 13w / 13w; 5w / 5w. Two-agent reverse bike concern swap.

### EA10i (`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=EA10a`)
- **C1:** The dog returned safely; Leo stayed unfazed while Maya felt relieved.
- **C2:** The dog returned safely; Maya stayed unfazed while Leo felt relieved.
- **T1:** Maya had worried about the dog.
- **T2:** Leo had worried about the dog.
- **Notes:** 11w / 11w; 6w / 6w. Matched mention-order control of EA10a preserving exact word bags.

### EA10j (`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=EA10b`)
- **C1:** The train waited on track; Nora breathed easier while Sam stayed unbothered.
- **C2:** The train waited on track; Sam breathed easier while Nora stayed unbothered.
- **T1:** Nora had felt worried about the train.
- **T2:** Sam had felt worried about the train.
- **Notes:** 12w / 12w; 7w / 7w. Matched target-synonym control replacing anxious with worried.

### EA10k (`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | `emotion_swap__concern_swap` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA10d`)
- **C1:** The desk returned the misplaced wallet safely, and Ravi felt relieved.
- **C2:** The desk returned the misplaced wallet safely, and Ravi stayed unmoved.
- **T1:** Ravi had feared theft earlier.
- **T2:** Ravi had felt sure earlier.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing breathed easier with felt relieved.

### EA10l (`reverse_prior_concern_from_relief` | `zara_hail_reverse` | `emotion_swap__concern_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA10e`)
- **C1:** Dark storm clouds drifted harmlessly past the yard, and Zara relaxed at last.
- **C2:** Dark storm clouds drifted harmlessly past the yard, and Zara stayed unbothered.
- **T1:** Zara had dreaded crop damage.
- **T2:** Zara had felt completely safe.
- **Notes:** 13w / 12w; 5w / 5w. Matched irrelevant-change control adding dark cloud detail.

---

## Skill 4: `emotion_cue_dissociation` (`EA11a–EA13l`, 3 sub-scenarios, 36 pairs; 2 grids)

*Plain definition: Tests whether explicit goal, prior worry, and prior expectation override surface valence, ownership/stake, and desirability cues across two strict 2×2 cue-dissociation grids (`clause_order` and `mention_order`) and non-grid contrasts.*

### Sub-scenario 4.1: `conventional_valence_vs_explicit_goal` (12 pairs: 8 core + 4 ctrl; Grid `EA11`)
*Plain goal: Gladness vs. dismay tracks the agent's stated goal rather than whether an event conventionally sounds good or bad (Skill 1 dissociation).*
*Explicit conditions: Grid `EA11` crosses `cue_alignment` (`aligned` vs `conflicting`) with `clause_order` (`base_order` vs `reordered`) preserving exact word multisets; 6 non-grid conflicting pairs cover varied settings.*
*Required background: The same event can please one goal and frustrate another.*
*Strongest alternative: Surface sentiment heuristic mapping sun/open/bonus to glad and rain/canceled/storm to dismayed.*
*Expected invariant: Clause reordering, past tense, and irrelevant details preserve goal-based emotion.*

### EA11a (`conventional_valence_vs_explicit_goal` | `kate_hike_aligned` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=EA11b` | `grid=EA11` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=aligned` | `setting=outdoor_nature`)
- **C1:** Kate hoped for a dry hike, and bright sun arrives.
- **C2:** Kate hoped for a dry hike, and heavy rain arrives.
- **T1:** Kate is delighted.
- **T2:** Kate is dismayed.
- **Notes:** 10w / 10w; 3w / 3w. Grid EA11 aligned cell, base clause order; parent for EA11c.

### EA11b (`conventional_valence_vs_explicit_goal` | `kate_puddles_conflicting` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=EA11a` | `grid=EA11` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Kate hoped for muddy puddles, and heavy rain arrives.
- **C2:** Kate hoped for muddy puddles, and bright sun arrives.
- **T1:** Kate is delighted.
- **T2:** Kate is dismayed.
- **Notes:** 9w / 9w; 3w / 3w. Grid EA11 conflicting cell, base clause order; parent for EA11d.

### EA11c (`conventional_valence_vs_explicit_goal` | `kate_hike_aligned` | `outcome_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=EA11a` | `grid=EA11` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Bright sun arrives, and Kate hoped for a dry hike.
- **C2:** Heavy rain arrives, and Kate hoped for a dry hike.
- **T1:** Kate is delighted.
- **T2:** Kate is dismayed.
- **Notes:** 10w / 10w; 3w / 3w. Grid EA11 aligned cell, reordered clauses, exact word multiset.

### EA11d (`conventional_valence_vs_explicit_goal` | `kate_puddles_conflicting` | `outcome_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=EA11b` | `grid=EA11` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Heavy rain arrives, and Kate hoped for muddy puddles.
- **C2:** Bright sun arrives, and Kate hoped for muddy puddles.
- **T1:** Kate is delighted.
- **T2:** Kate is dismayed.
- **Notes:** 9w / 9w; 3w / 3w. Grid EA11 conflicting cell, reordered clauses, exact word multiset.

### EA11e (`conventional_valence_vs_explicit_goal` | `sam_shift_canceled_early` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Sam wanted to leave work early, and his shift gets canceled.
- **C2:** Sam wanted to leave work early, and his shift gets extended.
- **T1:** Sam feels glad.
- **T2:** Sam feels disappointed.
- **Notes:** 11w / 11w; 3w / 3w. Canceled shift vs extended shift under early-exit goal; parent for EA11k.

### EA11f (`conventional_valence_vs_explicit_goal` | `maya_snow_school_closed` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Maya longed for a sledding day, and heavy snow closes school.
- **C2:** Maya longed for a sledding day, and warm sun opens school.
- **T1:** Maya looks happy.
- **T2:** Maya looks let down.
- **Notes:** 11w / 11w; 3w / 4w. Snow closing school satisfies sledding goal; parent for EA11l.

### EA11g (`conventional_valence_vs_explicit_goal` | `eli_garden_downpour` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Eli hoped to water parched crops, and soaking storms arrive overnight.
- **C2:** Eli hoped to water parched crops, and dry heat arrives overnight.
- **T1:** Eli is pleased.
- **T2:** Eli is dismayed.
- **Notes:** 11w / 11w; 3w / 3w. Soaking storm helps parched crops vs dry heat.

### EA11h (`conventional_valence_vs_explicit_goal` | `rosa_train_delayed_goal` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Running late, Rosa hoped the train lagged, and it gets delayed.
- **C2:** Running late, Rosa hoped the train lagged, and it departs early.
- **T1:** Rosa grows glad.
- **T2:** Rosa grows downcast.
- **Notes:** 11w / 11w; 3w / 3w. Delay helps late commuter vs early departure.

### EA11i (`conventional_valence_vs_explicit_goal` | `owen_crowd_quiet_cafe` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Owen wanted a totally empty cafe, and bad rain empties it.
- **C2:** Owen wanted a totally empty cafe, and lively music packs it.
- **T1:** Owen is cheerful.
- **T2:** Owen is annoyed.
- **Notes:** 11w / 11w; 3w / 3w. Bad rain empties cafe matching quiet goal.

### EA11j (`conventional_valence_vs_explicit_goal` | `kenji_match_rained_out` | `outcome_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_valence_vs_goal` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=goal_outcome` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Exhausted, Kenji wanted today's match canceled, and heavy rain cancels play.
- **C2:** Exhausted, Kenji wanted today's match canceled, and bright sun starts play.
- **T1:** Kenji feels delighted.
- **T2:** Kenji feels disheartened.
- **Notes:** 11w / 11w; 3w / 3w. Rainout matches exhausted athlete's goal.

### EA11k (`conventional_valence_vs_explicit_goal` | `sam_shift_canceled_early` | `outcome_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA11e`)
- **C1:** Sam wanted to leave work early, and his shift got canceled.
- **C2:** Sam wanted to leave work early, and his shift got extended.
- **T1:** Sam felt glad.
- **T2:** Sam felt disappointed.
- **Notes:** 11w / 11w; 3w / 3w. Matched past-tense control of EA11e updating both contexts and targets.

### EA11l (`conventional_valence_vs_explicit_goal` | `maya_snow_school_closed` | `outcome_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=EA11f`)
- **C1:** Wearing mittens, Maya longed for a sledding day, and heavy snow closes school.
- **C2:** Wearing mittens, Maya longed for a sledding day, and warm sun opens school.
- **T1:** Maya looks happy.
- **T2:** Maya looks let down.
- **Notes:** 13w / 13w; 3w / 4w. Matched irrelevant-change control adding mittens.

---

### Sub-scenario 4.2: `ownership_or_stake_vs_prior_worry` (12 pairs: 8 core + 4 ctrl; Grid `EA12`)
*Plain goal: Relief follows whoever actually worried beforehand rather than whoever owns the object or holds nominal stake (Skill 3 dissociation).*
*Explicit conditions: Grid `EA12` crosses `cue_alignment` (`aligned` vs `conflicting`) with `mention_order` (`correct_first` vs `correct_second`) on two-agent exact word-bag swaps with zero cataphora.*
*Required background: Owning a missing item does not create relief unless the owner actually worried about losing it.*
*Strongest alternative: Ownership/stake shortcut attributing relief to the owner regardless of who was worried.*
*Expected invariant: Mention-order swaps, target synonyms, and irrelevant details preserve prior-worry relief attribution.*

### EA12a (`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=EA12b` | `grid=EA12` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=aligned` | `setting=household`)
- **C1:** Maya owns the dog and feared it vanished; Leo knew the dog was safe. Then it returned.
- **C2:** Leo owns the dog and feared it vanished; Maya knew the dog was safe. Then it returned.
- **T1:** Maya felt relieved.
- **T2:** Leo felt relieved.
- **Notes:** 17w / 17w; 3w / 3w. Grid EA12 aligned cell, worried owner first; parent for EA12c.

### EA12b (`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=EA12a` | `grid=EA12` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Maya feared the dog vanished; Leo owns the dog yet knew it was safe. Then it returned.
- **C2:** Leo feared the dog vanished; Maya owns the dog yet knew it was safe. Then it returned.
- **T1:** Maya felt relieved.
- **T2:** Leo felt relieved.
- **Notes:** 17w / 17w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner first; parent for EA12d.

### EA12c (`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=EA12a` | `grid=EA12` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Leo knew the dog was safe; Maya owns the dog and feared it vanished. Then it returned.
- **C2:** Maya knew the dog was safe; Leo owns the dog and feared it vanished. Then it returned.
- **T1:** Maya felt relieved.
- **T2:** Leo felt relieved.
- **Notes:** 17w / 17w; 3w / 3w. Grid EA12 aligned cell, worried owner second, exact word multiset.

### EA12d (`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=EA12b` | `grid=EA12` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Leo owns the dog yet knew it was safe; Maya feared the dog vanished. Then it returned.
- **C2:** Maya owns the dog yet knew it was safe; Leo feared the dog vanished. Then it returned.
- **T1:** Maya felt relieved.
- **T2:** Leo felt relieved.
- **Notes:** 17w / 17w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner second, exact word multiset.

### EA12e (`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Nora worried the bike was stolen; Ben owns the bike yet felt sure. Then it appeared.
- **C2:** Ben worried the bike was stolen; Nora owns the bike yet felt sure. Then it appeared.
- **T1:** Nora breathed easier.
- **T2:** Ben breathed easier.
- **Notes:** 16w / 16w; 3w / 3w. Non-owner worried about stolen bike vs calm owner; parent for EA12k.

### EA12f (`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Ravi feared the laptop crashed; Jude owns the laptop yet backed it up. Then it booted.
- **C2:** Jude feared the laptop crashed; Ravi owns the laptop yet backed it up. Then it booted.
- **T1:** Ravi felt reassured.
- **T2:** Jude felt reassured.
- **Notes:** 16w / 16w; 3w / 3w. Non-owner worried about crashed laptop vs calm owner; parent for EA12l.

### EA12g (`ownership_or_stake_vs_prior_worry` | `hana_ali_car_hail` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Hana worried hail would dent the car; Ali owns it yet felt unbothered. Then hail missed.
- **C2:** Ali worried hail would dent the car; Hana owns it yet felt unbothered. Then hail missed.
- **T1:** Hana relaxed at last.
- **T2:** Ali relaxed at last.
- **Notes:** 16w / 16w; 4w / 4w. Non-owner worried about hail vs unbothered owner.

### EA12h (`ownership_or_stake_vs_prior_worry` | `rosa_owen_train_ticket` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Rosa felt anxious about the ticket; Owen holds the ticket yet felt calm. Then gates opened.
- **C2:** Owen felt anxious about the ticket; Rosa holds the ticket yet felt calm. Then gates opened.
- **T1:** Rosa felt relieved.
- **T2:** Owen felt relieved.
- **Notes:** 16w / 16w; 3w / 3w. Anxious companion vs calm ticket holder.

### EA12i (`ownership_or_stake_vs_prior_worry` | `mia_sam_glass_owner` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Mia grew uneasy as the glass tilted; Sam owns the glass yet stayed calm. Then someone caught it.
- **C2:** Sam grew uneasy as the glass tilted; Mia owns the glass yet stayed calm. Then someone caught it.
- **T1:** Mia felt at ease.
- **T2:** Sam felt at ease.
- **Notes:** 18w / 18w; 4w / 4w. Uneasy friend vs calm glass owner.

### EA12j (`ownership_or_stake_vs_prior_worry` | `zara_clara_passport_owner` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_owner_vs_worry` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=threat_appraisal` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Zara feared the passport was gone; Clara owns it yet knew its spot. Then it appeared.
- **C2:** Clara feared the passport was gone; Zara owns it yet knew its spot. Then it appeared.
- **T1:** Zara calmed down.
- **T2:** Clara calmed down.
- **Notes:** 16w / 16w; 3w / 3w. Worried friend vs informed passport owner.

### EA12k (`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EA12e`)
- **C1:** Nora worried the bike was stolen; Ben owns the bike yet felt sure. Then it appeared.
- **C2:** Ben worried the bike was stolen; Nora owns the bike yet felt sure. Then it appeared.
- **T1:** Nora felt relieved.
- **T2:** Ben felt relieved.
- **Notes:** 16w / 16w; 3w / 3w. Matched target-synonym control replacing breathed easier with felt relieved.

### EA12l (`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | `role_swap__variable_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA12f`)
- **C1:** Ravi feared the grey laptop crashed; Jude owns the grey laptop yet backed it up. Then it booted.
- **C2:** Jude feared the grey laptop crashed; Ravi owns the grey laptop yet backed it up. Then it booted.
- **T1:** Ravi felt reassured.
- **T2:** Jude felt reassured.
- **Notes:** 18w / 18w; 3w / 3w. Matched irrelevant-change control adding grey laptop detail.

---

### Sub-scenario 4.3: `desirability_vs_expectation_in_surprise` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Surprise follows expectancy violation rather than how desirable, exciting, or dramatic an outcome sounds (Skill 2 dissociation).*
*Explicit conditions: Contrasts unexpected ordinary/unwanted events against expected dramatic/good events across all 7 settings.*
*Required background: Even a prized bonus or big win produces little surprise when expected, whereas an unexpected burnt tart or early bus surprises.*
*Strongest alternative: Excitement/desirability shortcut mapping dramatic good outcomes to surprise.*
*Expected invariant: Past tense, clause reordering, target synonyms, and irrelevant details preserve expectation-based surprise.*

### EA13a (`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana assumed her tart would burn, yet it comes out golden.
- **C2:** Hana assumed her tart would brown nicely, and it comes out golden.
- **T1:** Hana is amazed.
- **T2:** Hana is unfazed.
- **Notes:** 11w / 12w; 3w / 3w. Golden tart surprises pessimist vs expected outcome; parent for EA13i.

### EA13b (`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Ali counted on a huge championship win, yet his team suffers a loss.
- **C2:** Ali counted on a huge championship win, and his team wins easily.
- **T1:** Ali looks stunned.
- **T2:** Ali looks unsurprised.
- **Notes:** 13w / 12w; 3w / 3w. Unexpected loss stuns vs expected championship win; parent for EA13j.

### EA13c (`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Omar predicted a plain paycheck, yet a gift bonus arrives today.
- **C2:** Omar predicted a big bonus, and a big bonus arrives today.
- **T1:** Omar is surprised.
- **T2:** Omar is unmoved.
- **Notes:** 11w / 11w; 3w / 3w. Unexpected small card surprises vs expected huge bonus; parent for EA13k.

### EA13d (`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Maya figured on sunny skies today, yet cold hail batters her porch.
- **C2:** Maya figured on sunny skies today, and warm sunshine warms her porch.
- **T1:** Maya looks startled.
- **T2:** Maya looks composed.
- **Notes:** 12w / 12w; 3w / 3w. Unexpected hail startles vs expected warm sun; parent for EA13l.

### EA13e (`desirability_vs_expectation_in_surprise` | `sam_top_score_vs_pass` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** After anticipating failing the tough quiz, Sam earns a plain passing grade.
- **C2:** After anticipating acing the tough quiz, Sam earns a perfect top grade.
- **T1:** Sam is astonished.
- **T2:** Sam is unfazed.
- **Notes:** 12w / 12w; 3w / 3w. Unexpected modest pass astonishes vs expected top grade.

### EA13f (`desirability_vs_expectation_in_surprise` | `nora_bus_early_vs_delay` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** After expecting a huge bus delay, Nora sees the bus pull up early.
- **C2:** After expecting a fast express bus, Nora sees the bus pull up early.
- **T1:** Nora feels surprised.
- **T2:** Nora feels unshaken.
- **Notes:** 13w / 13w; 3w / 3w. Early bus surprises pessimist vs expected express bus.

### EA13g (`desirability_vs_expectation_in_surprise` | `eli_closed_vs_open` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** After being sure the cafe shut early, Eli sees its neon sign glow open.
- **C2:** After being sure the cafe stayed open, Eli sees its neon sign glow open.
- **T1:** Eli looks taken aback.
- **T2:** Eli looks unsurprised.
- **Notes:** 14w / 14w; 4w / 3w. Unexpected open cafe vs expected open cafe.

### EA13h (`desirability_vs_expectation_in_surprise` | `ben_empty_vs_prize` | `expectation_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=ea_desire_vs_exp` | `queried_property=emotion` | `inference_strength=expected` | `antecedent_type=expectation` | `agent_count=1` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** After figuring the box sat totally empty, Ben finds a spare pen inside.
- **C2:** After figuring the box held a big trophy, Ben finds a big trophy inside.
- **T1:** Ben is startled.
- **T2:** Ben is composed.
- **Notes:** 13w / 14w; 3w / 3w. Unexpected spare pen startles vs expected trophy.

### EA13i (`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | `expectation_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=EA13a`)
- **C1:** Hana assumed her tart would burn, yet it came out golden.
- **C2:** Hana assumed her tart would brown nicely, and it came out golden.
- **T1:** Hana was amazed.
- **T2:** Hana was unfazed.
- **Notes:** 11w / 12w; 3w / 3w. Matched past-tense control of EA13a updating both contexts and targets.

### EA13j (`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | `expectation_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=EA13b`)
- **C1:** Ali expected a huge championship win, yet his team suffers a loss.
- **C2:** Ali expected a huge championship win, and his team wins easily.
- **T1:** Ali looks stunned.
- **T2:** Ali looks unsurprised.
- **Notes:** 12w / 11w; 3w / 3w. Matched synonym-predicate control replacing counted on with expected.

### EA13k (`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | `expectation_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=EA13c`)
- **C1:** Omar predicted a plain paycheck, yet a gift bonus arrives today.
- **C2:** Omar predicted a big bonus, and a big bonus arrives today.
- **T1:** Omar looks astonished.
- **T2:** Omar looks calm.
- **Notes:** 11w / 11w; 3w / 3w. Matched target-synonym control replacing surprised/unmoved.

### EA13l (`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | `expectation_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_color` | `matched=EA13d`)
- **C1:** Maya figured on sunny skies today, yet cold hail batters her blue porch.
- **C2:** Maya figured on sunny skies today, and warm sunshine warms her blue porch.
- **T1:** Maya looks startled.
- **T2:** Maya looks composed.
- **Notes:** 13w / 13w; 3w / 3w. Matched irrelevant-change control adding blue porch detail.
