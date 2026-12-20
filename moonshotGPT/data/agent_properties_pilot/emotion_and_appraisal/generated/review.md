# Agent properties: emotion_and_appraisal

Compiled release `agent_properties_v0_1` containing **156 pairs** across **1 family**, **4 skills**, **13 sub-scenarios**, and **104 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `emotion_and_appraisal` | `goal_outcome_and_blocked_progress` | 3 | 24 | 36 (24 + 12) | 25.00% |
| `emotion_and_appraisal` | `expectation_and_surprise` | 3 | 24 | 36 (24 + 12) | 25.00% |
| `emotion_and_appraisal` | `threat_fear_and_relief` | 4 | 32 | 48 (32 + 16) | 25.00% |
| `emotion_and_appraisal` | `emotion_cue_dissociation` | 3 | 24 | 36 (24 + 12) | 25.00% |

## Family: `emotion_and_appraisal` (104 scenes, 156 pairs)

### EA01a (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `ben_rain_vs_sun_goal` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03a`)

**Context1:** Ben hoped for rain all morning, and steady rain arrives.

**Context2:** Ben hoped for sun all morning, and steady rain arrives.

**Target1:** Ben is pleased.

**Target2:** Ben is disappointed.

Review: 10w / 10w; 3w / 3w. Neutral rain outcome matching vs missing goal; forward match for EA03a and parent for EA01i.

### EA01b (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `rosa_rye_bread_stock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/4 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_goal_shop` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03b`)

**Context1:** Rosa came to buy rye bread, and one fresh loaf remains.

**Context2:** Rosa came to buy rye bread, and every loaf sold out.

**Target1:** Rosa looks happy.

**Target2:** Rosa looks let down.

Review: 11w / 11w; 3w / 4w. Bakery stock meets vs misses goal; forward match for EA03b and parent for EA01j.

### EA01c (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `nora_meeting_canceled` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_goal_meeting` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03c`)

**Context1:** When the Friday meeting gets canceled, Nora had hoped to skip it.

**Context2:** When the Friday meeting gets canceled, Nora had hoped to attend it.

**Target1:** Nora grows glad.

**Target2:** Nora grows dismayed.

Review: 12w / 12w; 3w / 3w. Canceled meeting matches vs misses goal; forward match for EA03c.

### EA01d (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `eli_bus_arrival_goal` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_goal_transit` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli ran to catch the last train, and its doors stay open.

**Context2:** Eli ran to catch the last train, and its doors pull away.

**Target1:** Eli is delighted.

**Target2:** Eli is downcast.

Review: 12w / 12w; 3w / 3w. Catching vs missing last train; parent for EA01k.

### EA01e (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `amina_track_qualify` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_goal_contest` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After training hard for the final race, Amina wins a lane.

**Context2:** After training hard for the final race, Amina misses the cut.

**Target1:** Amina looks cheerful.

**Target2:** Amina looks disheartened.

Review: 11w / 11w; 3w / 3w. Making vs missing final race lane.

### EA01f (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `sam_exam_threshold` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_goal_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After studying all week for the exam, Sam clears the passing score.

**Context2:** After studying all week for the exam, Sam falls short of passing.

**Target1:** Sam is thrilled.

**Target2:** Sam is disappointed.

Review: 12w / 12w; 3w / 3w. Clearing vs falling short of exam passing score; parent for EA01l.

### EA01g (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `hana_cake_bake` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_goal_bake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After baking bread for family dinner, Hana sees the loaf rise high.

**Context2:** After baking bread for family dinner, Hana sees the loaf turn flat.

**Target1:** Hana feels glad.

**Target2:** Hana feels disappointed.

Review: 12w / 12w; 3w / 3w. High-risen vs flat dinner loaf.

### EA01h (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `jude_seeds_sprout` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_goal_garden` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude wanted cool mist over his seedlings, and cool mist rolls in.

**Context2:** Jude wanted warm dry air over his seedlings, and cool mist rolls in.

**Target1:** Jude is pleased.

**Target2:** Jude is dismayed.

Review: 12w / 13w; 3w / 3w. Cool mist matches vs misses garden goal.

### EA01i (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `ben_rain_vs_sun_goal` | design=`goal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01a` | parent=`EA01a`)

**Context1:** Steady rain arrives, and Ben hoped for rain all morning.

**Context2:** Steady rain arrives, and Ben hoped for sun all morning.

**Target1:** Ben is pleased.

**Target2:** Ben is disappointed.

Review: 10w / 10w; 3w / 3w. Matched clause-order control of EA01a preserving exact word bags.

### EA01j (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `rosa_rye_bread_stock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/4 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ea_goal_shop` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01b` | parent=`EA01b`)

**Context1:** Rosa came to buy rye bread, and one fresh loaf remained.

**Context2:** Rosa came to buy rye bread, and every loaf sold out.

**Target1:** Rosa looked happy.

**Target2:** Rosa looked let down.

Review: 11w / 11w; 3w / 4w. Matched past-tense control of EA01b updating both contexts and targets.

### EA01k (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `eli_bus_arrival_goal` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_goal_transit` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01d` | parent=`EA01d`)

**Context1:** Eli ran to catch the last train, and its doors stay open.

**Context2:** Eli ran to catch the last train, and its doors pull away.

**Target1:** Eli feels glad.

**Target2:** Eli feels let down.

Review: 12w / 12w; 3w / 4w. Matched target-synonym control replacing delighted/downcast.

### EA01l (skill=`goal_outcome_and_blocked_progress` | sub=`goal_satisfaction_and_disappointment` | `sam_exam_threshold` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`school_study` | regularity_id=`ea_goal_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA01f` | parent=`EA01f`)

**Context1:** After studying all week with a blue pen for the exam, Sam clears the passing score.

**Context2:** After studying all week with a blue pen for the exam, Sam falls short of passing.

**Target1:** Sam is thrilled.

**Target2:** Sam is disappointed.

Review: 16w / 16w; 3w / 3w. Matched irrelevant-change control adding blue pen detail.

### EA02a (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `owen_printer_jam` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_block_printer` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA03d`)

**Context1:** Owen rushes to print his report, and the printer jams every page.

**Context2:** Owen rushes to print his report, and the printer prints every page.

**Target1:** Owen looks frustrated.

**Target2:** Owen looks calm.

Review: 12w / 12w; 3w / 3w. Printer jams vs prints smoothly; forward match for EA03d and parent for EA02i.

### EA02b (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `priya_essay_noise` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_block_noise` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya tries to finish her essay as loud noise stalls every line.

**Context2:** Priya tries to finish her essay as steady quiet helps every line.

**Target1:** Priya is annoyed.

**Target2:** Priya is satisfied.

Review: 12w / 12w; 3w / 3w. Loud noise stalls vs steady quiet helps essay; parent for EA02j.

### EA02c (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `amina_zipper_stuck` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_block_zipper` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina hurries to dress, and her coat zipper snags over and over.

**Context2:** Amina hurries to dress, and her coat zipper glides straight up easily.

**Target1:** Amina becomes exasperated.

**Target2:** Amina remains composed.

Review: 12w / 12w; 3w / 3w. Repeatedly snagging vs gliding coat zipper; parent for EA02k.

### EA02d (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `ali_traffic_gridlock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_block_traffic` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While hurrying to a clinic visit, Ali watches every street light turn red.

**Context2:** While hurrying to a clinic visit, Ali watches every street light stay green.

**Target1:** Ali grows irritated.

**Target2:** Ali stays at ease.

Review: 13w / 13w; 3w / 4w. Red lights stalling vs green lights flowing; parent for EA02l.

### EA02e (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `clara_wifi_drops` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_block_wifi` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While sending a client file at the cafe, Clara watches the connection drop repeatedly.

**Context2:** While sending a client file at the cafe, Clara watches the connection upload smoothly.

**Target1:** Clara grows impatient.

**Target2:** Clara stays content.

Review: 14w / 14w; 3w / 3w. Dropping vs smooth cafe connection.

### EA02f (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `kenji_tennis_rain` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_block_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji sets up his match, and drifting fog pauses play every five minutes.

**Context2:** Kenji sets up his match, and clear skies keep play moving nonstop.

**Target1:** Kenji becomes aggravated.

**Target2:** Kenji remains relaxed.

Review: 13w / 12w; 3w / 3w. Fog pausing vs clear skies moving tennis match.

### EA02g (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `zara_jar_lid` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_block_lid` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** While dinner boils over, Zara twists the stuck sauce lid repeatedly.

**Context2:** While dinner simmers, Zara twists the loose sauce lid straight off.

**Target1:** Zara looks frustrated.

**Target2:** Zara looks calm.

Review: 11w / 11w; 3w / 3w. Stuck vs loose jar lid while cooking.

### EA02h (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `ravi_muddy_boot` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_block_trail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi marches toward camp, and thick mud traps his boots every step.

**Context2:** Ravi marches toward camp, and firm gravel carries his boots every step.

**Target1:** Ravi is irritated.

**Target2:** Ravi is unbothered.

Review: 12w / 12w; 3w / 3w. Mud trapping vs firm gravel carrying boots.

### EA02i (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `owen_printer_jam` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ea_block_printer` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02a` | parent=`EA02a`)

**Context1:** Owen rushed to print his report, and the printer jammed every page.

**Context2:** Owen rushed to print his report, and the printer printed every page.

**Target1:** Owen grew frustrated.

**Target2:** Owen stayed calm.

Review: 12w / 12w; 3w / 3w. Matched past-tense control of EA02a updating both contexts and targets.

### EA02j (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `priya_essay_noise` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`ea_block_noise` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02b` | parent=`EA02b`)

**Context1:** Loud noise stalls every line as Priya tries to finish her essay.

**Context2:** Steady quiet helps every line as Priya tries to finish her essay.

**Target1:** Priya is annoyed.

**Target2:** Priya is satisfied.

Review: 12w / 12w; 3w / 3w. Matched clause-order control of EA02b preserving exact word bags.

### EA02k (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `amina_zipper_stuck` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`ea_block_zipper` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02c` | parent=`EA02c`)

**Context1:** Amina hurries to dress, and her coat zipper snags over and over.

**Context2:** Amina hurries to dress, and her coat zipper glides straight up easily.

**Target1:** Amina is not composed.

**Target2:** Amina is not exasperated.

Review: 12w / 12w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA02l (skill=`goal_outcome_and_blocked_progress` | sub=`blocked_progress_and_frustration` | `ali_traffic_gridlock` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | regularity_id=`ea_block_traffic` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA02d` | parent=`EA02d`)

**Context1:** While rushing to a clinic visit, Ali watches every street light turn red.

**Context2:** While rushing to a clinic visit, Ali watches every street light stay green.

**Target1:** Ali grows irritated.

**Target2:** Ali stays at ease.

Review: 13w / 13w; 3w / 4w. Matched synonym-predicate control replacing hurrying with rushing.

### EA03a (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `ben_rain_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA01a`)

**Context1:** Heavy clouds pour down all morning, and Ben feels glad.

**Context2:** Heavy clouds pour down all morning, and Ben feels disappointed.

**Target1:** Ben hoped for rain.

**Target2:** Ben hoped for sun.

Review: 10w / 10w; 4w / 4w. Reverse weather goal diagnosis matching EA01a; parent for EA03i.

### EA03b (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `rosa_bakery_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`ea_goal_shop` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA01b`)

**Context1:** One fresh rye loaf remains at closing, and Rosa looks delighted.

**Context2:** One fresh rye loaf remains at closing, and Rosa looks let down.

**Target1:** Rosa wanted to buy dinner bread.

**Target2:** Rosa wanted the shelf cleared early.

Review: 11w / 12w; 6w / 6w. Reverse bakery goal diagnosis matching EA01b.

### EA03c (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `nora_meeting_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_goal_meeting` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA01c`)

**Context1:** The Friday meeting gets canceled abruptly, and Nora looks pleased.

**Context2:** The Friday meeting gets canceled abruptly, and Nora looks let down.

**Target1:** Nora wanted to skip the meeting.

**Target2:** Nora wanted to attend the meeting.

Review: 10w / 11w; 6w / 6w. Reverse meeting goal diagnosis matching EA01c; parent for EA03j.

### EA03d (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `owen_printer_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_block_printer` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA02a`)

**Context1:** The office printer jams repeatedly, and Owen grows exasperated.

**Context2:** The office printer jams repeatedly, and Owen stays unbothered.

**Target1:** Owen needed pages printed fast.

**Target2:** Owen had no urgent printing.

Review: 9w / 9w; 5w / 5w. Reverse printer urgency diagnosis matching EA02a.

### EA03e (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `leo_bus_delayed_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ea_goal_delay` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The noon bus runs twenty minutes late, and Leo looks thrilled.

**Context2:** The noon bus runs twenty minutes late, and Leo looks dismayed.

**Target1:** Leo needed more time beforehand.

**Target2:** Leo needed to leave earlier.

Review: 11w / 11w; 5w / 5w. Reverse transit delay goal diagnosis; parent for EA03k.

### EA03f (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `mia_game_snow_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`ea_goal_snow` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Heavy snow cancels the outdoor match, and Mia looks cheerful.

**Context2:** Heavy snow cancels the outdoor match, and Mia looks downcast.

**Target1:** Mia hoped to skip playing.

**Target2:** Mia hoped to play today.

Review: 10w / 10w; 5w / 5w. Reverse canceled match goal diagnosis; parent for EA03l.

### EA03g (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `clara_class_ends_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ea_goal_class` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The afternoon lecture finishes early, and Clara looks pleased.

**Context2:** The afternoon lecture finishes early, and Clara looks disappointed.

**Target1:** Clara hoped to leave sooner.

**Target2:** Clara hoped to hear more.

Review: 9w / 9w; 5w / 5w. Reverse lecture length goal diagnosis.

### EA03h (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `omar_guests_leave_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`ea_goal_guests` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Dinner guests head home early, and Omar looks delighted.

**Context2:** Dinner guests head home early, and Omar looks disheartened.

**Target1:** Omar wanted a quiet evening.

**Target2:** Omar wanted a longer visit.

Review: 9w / 9w; 5w / 5w. Reverse early departure goal diagnosis.

### EA03i (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `ben_rain_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ea_goal_weather` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03a` | parent=`EA03a`)

**Context1:** Heavy clouds poured down all morning, and Ben felt glad.

**Context2:** Heavy clouds poured down all morning, and Ben felt disappointed.

**Target1:** Ben had hoped for rain.

**Target2:** Ben had hoped for sun.

Review: 10w / 10w; 5w / 5w. Matched past-tense control of EA03a updating both contexts and targets.

### EA03j (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `nora_meeting_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`ea_goal_meeting` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03c` | parent=`EA03c`)

**Context1:** Nora looks pleased, and the Friday meeting gets canceled abruptly.

**Context2:** Nora looks let down, and the Friday meeting gets canceled abruptly.

**Target1:** Nora wanted to skip the meeting.

**Target2:** Nora wanted to attend the meeting.

Review: 10w / 11w; 6w / 6w. Matched clause-order control of EA03c preserving exact word bags.

### EA03k (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `leo_bus_delayed_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | regularity_id=`ea_goal_delay` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03e` | parent=`EA03e`)

**Context1:** The noon bus runs twenty minutes late, and Leo seems thrilled.

**Context2:** The noon bus runs twenty minutes late, and Leo seems dismayed.

**Target1:** Leo needed more time beforehand.

**Target2:** Leo needed to leave earlier.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing looks with seems.

### EA03l (skill=`goal_outcome_and_blocked_progress` | sub=`reverse_goal_from_emotion` | `mia_game_snow_reverse` | design=`emotion_swap__goal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`sport_recreation` | regularity_id=`ea_goal_snow` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA03f` | parent=`EA03f`)

**Context1:** Heavy snow cancels the Saturday outdoor match, and Mia looks cheerful.

**Context2:** Heavy snow cancels the Saturday outdoor match, and Mia looks downcast.

**Target1:** Mia hoped to skip playing.

**Target2:** Mia hoped to play today.

Review: 11w / 11w; 5w / 5w. Matched irrelevant-change control adding Saturday detail.

### EA04a (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `maya_leo_thermos` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06a`)

**Context1:** Maya assumed tea filled the thermos, while Leo figured soup did. Then soup poured out.

**Context2:** Leo assumed tea filled the thermos, while Maya figured soup did. Then soup poured out.

**Target1:** Maya looks surprised.

**Target2:** Leo looks surprised.

Review: 15w / 15w; 3w / 3w. Two-agent thermos swap with varied verbs; forward match for EA06a and parent for EA04i.

### EA04b (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `sam_bus_early` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam counted on the bus arriving late, and it pulls up early.

**Context2:** Sam counted on the bus arriving early, and it pulls up early.

**Target1:** Sam is startled.

**Target2:** Sam is unfazed.

Review: 12w / 12w; 3w / 3w. Early bus surprises vs matches expectation; parent for EA04j.

### EA04c (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `rosa_blue_wall_paint` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_exp_paint` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa predicted the lobby wall would stay beige, yet it looks green.

**Context2:** Rosa predicted the lobby wall would turn green, and it looks green.

**Target1:** Rosa looks taken aback.

**Target2:** Rosa looks unmoved.

Review: 12w / 12w; 4w / 3w. Green lobby wall violates vs matches prediction.

### EA04d (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `jude_kate_lunch_menu` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Jude anticipated pasta at noon, while Kate expected rice. Then rice arrived.

**Context2:** Kate anticipated pasta at noon, while Jude expected rice. Then rice arrived.

**Target1:** Jude is amazed.

**Target2:** Kate is amazed.

Review: 12w / 12w; 3w / 3w. Two-agent cafe lunch swap; parent for EA04k.

### EA04e (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `owen_class_guest` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_exp_guest` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen was sure the history teacher would speak, yet a visitor enters.

**Context2:** Owen was sure a guest visitor would speak, and a visitor enters.

**Target1:** Owen appears astonished.

**Target2:** Owen appears composed.

Review: 12w / 12w; 3w / 3w. Unexpected vs expected classroom guest speaker.

### EA04f (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `hana_court_surface` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_exp_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana figured the match would play indoors, yet crews set nets outdoors.

**Context2:** Hana figured the match would play outdoors, and crews set nets outdoors.

**Target1:** Hana feels stunned.

**Target2:** Hana feels unshaken.

Review: 12w / 12w; 3w / 3w. Outdoor vs expected indoor court setup; parent for EA04l.

### EA04g (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `eli_zara_parcel` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_parcel` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli guessed books filled the parcel, while Zara predicted shoes. Then shoes appeared.

**Context2:** Zara guessed books filled the parcel, while Eli predicted shoes. Then shoes appeared.

**Target1:** Eli looks startled.

**Target2:** Zara looks startled.

Review: 13w / 13w; 3w / 3w. Two-agent parcel contents swap.

### EA04h (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `ravi_trail_turn` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_exp_trail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After anticipating a dry dirt trail, Ravi finds gravel covers every mile.

**Context2:** After anticipating a wide gravel trail, Ravi finds gravel covers every mile.

**Target1:** Ravi is surprised.

**Target2:** Ravi is unsurprised.

Review: 12w / 12w; 3w / 3w. Gravel trail vs expected dirt trail.

### EA04i (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `maya_leo_thermos` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA04a` | parent=`EA04a`)

**Context1:** Leo figured soup did, while Maya assumed tea filled the thermos. Then soup poured out.

**Context2:** Maya figured soup did, while Leo assumed tea filled the thermos. Then soup poured out.

**Target1:** Maya looks surprised.

**Target2:** Leo looks surprised.

Review: 15w / 15w; 3w / 3w. Matched mention-order control of EA04a preserving exact word bags.

### EA04j (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `sam_bus_early` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA04b` | parent=`EA04b`)

**Context1:** Sam counted on the bus arriving late, and it pulled up early.

**Context2:** Sam counted on the bus arriving early, and it pulled up early.

**Target1:** Sam was startled.

**Target2:** Sam was unfazed.

Review: 12w / 12w; 3w / 3w. Matched past-tense control of EA04b updating both contexts and targets.

### EA04k (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `jude_kate_lunch_menu` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA04d` | parent=`EA04d`)

**Context1:** Jude anticipated pasta at noon, while Kate expected rice. Then rice arrived.

**Context2:** Kate anticipated pasta at noon, while Jude expected rice. Then rice arrived.

**Target1:** Jude looks astonished.

**Target2:** Kate looks astonished.

Review: 12w / 12w; 3w / 3w. Matched target-synonym control replacing amazed with astonished.

### EA04l (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `hana_court_surface` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`sport_recreation` | regularity_id=`ea_exp_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA04f` | parent=`EA04f`)

**Context1:** Hana figured the match would play indoors, yet crews set blue nets outdoors.

**Context2:** Hana figured the match would play outdoors, and crews set blue nets outdoors.

**Target1:** Hana feels stunned.

**Target2:** Hana feels unshaken.

Review: 13w / 13w; 3w / 3w. Matched irrelevant-change control adding blue net detail.

### EA05a (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06b`)

**Context1:** Clara figured on a low quiz grade, yet she finishes top in class.

**Context2:** Clara figured on a top quiz grade, and she finishes top in class.

**Target1:** Clara is astonished.

**Target2:** Clara is unsurprised.

Review: 13w / 13w; 3w / 3w. Pleasant surprise on top quiz grade; forward match for EA06b and parent for EA05i.

### EA05b (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ali_court_loss` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06c`)

**Context1:** Ali counted on an easy win today, yet his team loses badly.

**Context2:** Ali counted on a tough loss today, and his team loses badly.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 12w / 12w; 3w / 3w. Unpleasant surprise on court loss; forward match for EA06c and parent for EA05j.

### EA05c (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Omar assumed his paycheck would stay plain, yet a huge bonus appears.

**Context2:** Omar assumed his paycheck would hold a bonus, and a bonus appears.

**Target1:** Omar is amazed.

**Target2:** Omar is composed.

Review: 12w / 12w; 3w / 3w. Pleasant surprise on paycheck bonus; parent for EA05k.

### EA05d (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_exp_closed` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya was sure her favorite bakery stood open, yet locked shutters greet her.

**Context2:** Priya was sure her favorite bakery stood closed, and locked shutters greet her.

**Target1:** Priya looks taken aback.

**Target2:** Priya looks unfazed.

Review: 13w / 13w; 4w / 3w. Unpleasant surprise at locked bakery; parent for EA05l.

### EA05e (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `leo_hike_sunshine` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_exp_sun` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After predicting harsh rain on the ridge, Leo finds bright sun warms the trail.

**Context2:** After predicting bright sun on the ridge, Leo finds bright sun warms the trail.

**Target1:** Leo grows surprised.

**Target2:** Leo stays unmoved.

Review: 14w / 14w; 3w / 3w. Pleasant surprise on sunny hike.

### EA05f (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `mia_train_delayed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_exp_delay` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After anticipating a smooth punctual ride, Mia sees the board post a massive delay.

**Context2:** After anticipating a long evening delay, Mia sees the board post a massive delay.

**Target1:** Mia looks startled.

**Target2:** Mia looks unshaken.

Review: 14w / 14w; 3w / 3w. Unpleasant surprise on posted train delay.

### EA05g (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `nora_raffle_win` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_exp_raffle` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora expected her ticket to lose completely, yet her name wins first prize.

**Context2:** Nora expected her ticket to win easily, and her name wins first prize.

**Target1:** Nora is stunned.

**Target2:** Nora is unsurprised.

Review: 13w / 13w; 3w / 3w. Pleasant surprise on raffle win.

### EA05h (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ben_pie_burnt` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_exp_pie` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben expected a golden crisp crust, yet black smoke pours off the pie.

**Context2:** Ben expected a burnt ruined crust, and black smoke pours off the pie.

**Target1:** Ben feels astonished.

**Target2:** Ben feels unmoved.

Review: 13w / 13w; 3w / 3w. Unpleasant surprise on burnt pie.

### EA05i (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05a` | parent=`EA05a`)

**Context1:** Clara figured on a low quiz grade, yet she finished top in class.

**Context2:** Clara figured on a top quiz grade, and she finished top in class.

**Target1:** Clara was astonished.

**Target2:** Clara was unsurprised.

Review: 13w / 13w; 3w / 3w. Matched past-tense control of EA05a updating both contexts and targets.

### EA05j (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ali_court_loss` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`target_form` | target_form=`negated` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05b` | parent=`EA05b`)

**Context1:** Ali counted on an easy win today, yet his team loses badly.

**Context2:** Ali counted on a tough loss today, and his team loses badly.

**Target1:** Ali is not unsurprised.

**Target2:** Ali is not stunned.

Review: 12w / 12w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA05k (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05c` | parent=`EA05c`)

**Context1:** Omar believed his paycheck would stay plain, yet a huge bonus appears.

**Context2:** Omar believed his paycheck would hold a bonus, and a bonus appears.

**Target1:** Omar is amazed.

**Target2:** Omar is composed.

Review: 12w / 12w; 3w / 3w. Matched synonym-predicate control replacing assumed with believed.

### EA05l (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/3 | control=`irrelevant_change` | irrelevant_change=`weather_detail` | setting=`shop_cafe` | regularity_id=`ea_exp_closed` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05d` | parent=`EA05d`)

**Context1:** Under pale clouds, Priya was sure her favorite bakery stood open, yet locked shutters greet her.

**Context2:** Under pale clouds, Priya was sure her favorite bakery stood closed, and locked shutters greet her.

**Target1:** Priya looks taken aback.

**Target2:** Priya looks unfazed.

Review: 16w / 16w; 4w / 3w. Matched irrelevant-change control adding pale clouds.

### EA06a (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `maya_leo_thermos_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA04a`)

**Context1:** Soup pours from the thermos; Maya stays unfazed while Leo looks startled.

**Context2:** Soup pours from the thermos; Leo stays unfazed while Maya looks startled.

**Target1:** Maya figured soup sat inside.

**Target2:** Leo figured soup sat inside.

Review: 12w / 12w; 5w / 5w. Two-agent reverse thermos expectation; matches EA04a and parent for EA06i.

### EA06b (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `clara_grade_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA05a`)

**Context1:** Clara's quiz comes back with full marks, and she looks astonished.

**Context2:** Clara's quiz comes back with full marks, and she looks unsurprised.

**Target1:** Clara predicted a low score.

**Target2:** Clara predicted a high score.

Review: 11w / 11w; 5w / 5w. Reverse quiz expectation diagnosis matching EA05a; parent for EA06j.

### EA06c (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `ali_loss_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA05b`)

**Context1:** Ali's team loses by twenty points, and he looks stunned.

**Context2:** Ali's team loses by twenty points, and he looks unmoved.

**Target1:** Ali counted on winning easily.

**Target2:** Ali counted on falling short.

Review: 10w / 10w; 5w / 5w. Reverse game loss expectation diagnosis matching EA05b.

### EA06d (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `sam_train_early_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The bus pulls in ten minutes early, and Sam looks amazed.

**Context2:** The bus pulls in ten minutes early, and Sam looks composed.

**Target1:** Sam assumed it ran late.

**Target2:** Sam assumed it ran early.

Review: 11w / 11w; 5w / 5w. Reverse bus arrival expectation diagnosis; parent for EA06k.

### EA06e (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `jude_kate_menu_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Lunch plates hold rice; Jude appears taken aback while Kate appears unshaken.

**Context2:** Lunch plates hold rice; Kate appears taken aback while Jude appears unshaken.

**Target1:** Kate anticipated rice at lunch.

**Target2:** Jude anticipated rice at lunch.

Review: 12w / 12w; 5w / 5w. Two-agent reverse lunch expectation swap.

### EA06f (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `omar_bonus_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** An extra bonus lands in Omar's account, and he looks amazed.

**Context2:** An extra bonus lands in Omar's account, and he looks unfazed.

**Target1:** Omar expected normal base pay.

**Target2:** Omar expected the extra payout.

Review: 11w / 11w; 5w / 5w. Reverse bonus expectation diagnosis; parent for EA06l.

### EA06g (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `ravi_trail_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ea_exp_trail` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Smooth gravel lines the mountain path, and Ravi looks startled.

**Context2:** Smooth gravel lines the mountain path, and Ravi looks unsurprised.

**Target1:** Ravi pictured muddy dirt ahead.

**Target2:** Ravi pictured smooth gravel ahead.

Review: 10w / 10w; 5w / 5w. Reverse trail surface expectation diagnosis.

### EA06h (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `eli_zara_parcel_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_parcel` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** The parcel holds running shoes; Eli looks astonished while Zara stays composed.

**Context2:** The parcel holds running shoes; Zara looks astonished while Eli stays composed.

**Target1:** Zara predicted shoes inside.

**Target2:** Eli predicted shoes inside.

Review: 12w / 12w; 4w / 4w. Two-agent reverse parcel expectation swap.

### EA06i (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `maya_leo_thermos_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA06a` | parent=`EA06a`)

**Context1:** Soup pours from the thermos; Leo looks startled while Maya stays unfazed.

**Context2:** Soup pours from the thermos; Maya looks startled while Leo stays unfazed.

**Target1:** Maya figured soup sat inside.

**Target2:** Leo figured soup sat inside.

Review: 12w / 12w; 5w / 5w. Matched mention-order control of EA06a preserving exact word bags.

### EA06j (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `clara_grade_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA06b` | parent=`EA06b`)

**Context1:** Clara's quiz came back with full marks, and she looked astonished.

**Context2:** Clara's quiz came back with full marks, and she looked unsurprised.

**Target1:** Clara had predicted a low score.

**Target2:** Clara had predicted a high score.

Review: 11w / 11w; 6w / 6w. Matched past-tense control of EA06b updating both contexts and targets.

### EA06k (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `sam_train_early_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA06d` | parent=`EA06d`)

**Context1:** Sam looks amazed, and the bus pulls in ten minutes early.

**Context2:** Sam looks composed, and the bus pulls in ten minutes early.

**Target1:** Sam assumed it ran late.

**Target2:** Sam assumed it ran early.

Review: 11w / 11w; 5w / 5w. Matched clause-order control of EA06d preserving exact word bags.

### EA06l (skill=`expectation_and_surprise` | sub=`reverse_expectation_from_surprise` | `omar_bonus_reverse` | design=`emotion_swap__expectation_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`expectation` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA06f` | parent=`EA06f`)

**Context1:** An extra bonus lands in Omar's account, and he seems amazed.

**Context2:** An extra bonus lands in Omar's account, and he seems unfazed.

**Target1:** Omar expected normal base pay.

**Target2:** Omar expected the extra payout.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing looks with seems.

### EA07a (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `hana_snake_vs_hose` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_threat_snake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** On the dim trail, Hana steps inches from a hissing wild snake.

**Context2:** On the dim trail, Hana steps inches from a coiled garden hose.

**Target1:** Hana feels alarmed.

**Target2:** Hana stays calm.

Review: 12w / 12w; 3w / 3w. Hissing snake vs coiled garden hose; parent for EA07i.

### EA07b (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `jude_toaster_sparks` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_threat_fire` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sharp orange sparks shoot from the kitchen toaster right beside Jude.

**Context2:** Light warm toast pops from the kitchen toaster right beside Jude.

**Target1:** Jude becomes frightened.

**Target2:** Jude remains relaxed.

Review: 11w / 11w; 3w / 3w. Toaster sparks vs warm toast; parent for EA07j.

### EA07c (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `ali_stray_dog` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:3/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_threat_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A huge growling stray dog lunges toward Ali in the narrow alley.

**Context2:** A tiny wagging puppy trots toward Ali in the narrow alley.

**Target1:** Ali grows afraid.

**Target2:** Ali stays at ease.

Review: 12w / 11w; 3w / 4w. Growling stray vs wagging puppy.

### EA07d (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `kate_cracking_ice` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_threat_ice` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Thin pond ice cracks sharply beneath Kate's skates far from shore.

**Context2:** Solid rink ice holds smoothly beneath Kate's skates near the wall.

**Target1:** Kate is scared.

**Target2:** Kate is composed.

Review: 11w / 11w; 3w / 3w. Cracking thin ice vs solid rink ice; parent for EA07k.

### EA07e (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `owen_glass_fall` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_threat_shelf` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A heavy glass shelf cracks loudly directly above Owen's cafe seat.

**Context2:** A sturdy wood shelf rests quietly directly above Owen's cafe seat.

**Target1:** Owen feels uneasy.

**Target2:** Owen feels steady.

Review: 11w / 11w; 3w / 3w. Cracking glass shelf vs sturdy wood shelf.

### EA07f (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `rosa_car_swerve` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_threat_car` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A speeding truck skids sideways across the wet crosswalk near Rosa.

**Context2:** A parked truck sits still beside the dry crosswalk near Rosa.

**Target1:** Rosa looks panicked.

**Target2:** Rosa looks unworried.

Review: 11w / 11w; 3w / 3w. Skidding vs parked truck near crosswalk.

### EA07g (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `priya_stage_speech_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_threat_social_stage` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Onstage before a packed silent hall, Priya drops her speech cards.

**Context2:** Backstage beside a smiling friend, Priya holds her speech cards.

**Target1:** Priya becomes nervous.

**Target2:** Priya remains calm.

Review: 11w / 10w; 3w / 3w. Social/performance fear dropping cards onstage vs chatting with friend; parent for EA07l.

### EA07h (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `amina_boss_review_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_threat_social_work` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** During a tense firing review with a frowning boss, Amina sits alone.

**Context2:** During a warm coffee chat with a friendly coworker, Amina sits alone.

**Target1:** Amina feels anxious.

**Target2:** Amina feels relaxed.

Review: 12w / 12w; 3w / 3w. Social evaluation fear vs warm coffee chat.

### EA07i (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `hana_snake_vs_hose` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ea_threat_snake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07a` | parent=`EA07a`)

**Context1:** On the dim trail, Hana stepped inches from a hissing wild snake.

**Context2:** On the dim trail, Hana stepped inches from a coiled garden hose.

**Target1:** Hana felt alarmed.

**Target2:** Hana stayed calm.

Review: 12w / 12w; 3w / 3w. Matched past-tense control of EA07a updating both contexts and targets.

### EA07j (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `jude_toaster_sparks` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`ea_threat_fire` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07b` | parent=`EA07b`)

**Context1:** Sharp orange sparks shoot from the kitchen toaster right beside Jude.

**Context2:** Light warm toast pops from the kitchen toaster right beside Jude.

**Target1:** Jude is not relaxed.

**Target2:** Jude is not frightened.

Review: 11w / 11w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA07k (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `kate_cracking_ice` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`sport_recreation` | regularity_id=`ea_threat_ice` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07d` | parent=`EA07d`)

**Context1:** Far from shore, thin pond ice cracks sharply beneath Kate's skates.

**Context2:** Near the wall, solid rink ice holds smoothly beneath Kate's skates.

**Target1:** Kate is scared.

**Target2:** Kate is composed.

Review: 11w / 11w; 3w / 3w. Matched clause-order control of EA07d preserving exact word bags.

### EA07l (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `priya_stage_speech_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:3/3 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`school_study` | regularity_id=`ea_threat_social_stage` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07g` | parent=`EA07g`)

**Context1:** Onstage in glasses before a packed silent hall, Priya drops her speech cards.

**Context2:** Backstage in glasses beside a smiling friend, Priya holds her speech cards.

**Target1:** Priya becomes nervous.

**Target2:** Priya remains calm.

Review: 13w / 12w; 3w / 3w. Matched irrelevant-change control adding glasses.

### EA08a (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10a`)

**Context1:** Maya was worried about the dog, while Leo was not. Then it returned.

**Context2:** Leo was worried about the dog, while Maya was not. Then it returned.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 13w / 13w; 3w / 3w. Agreed two-agent dog relief pattern; forward match for EA10a and parent for EA08i.

### EA08b (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10b`)

**Context1:** Nora felt anxious about the missed train, while Sam did not. Then it waited.

**Context2:** Sam felt anxious about the missed train, while Nora did not. Then it waited.

**Target1:** Nora felt relieved.

**Target2:** Sam felt relieved.

Review: 14w / 14w; 3w / 3w. Two-agent missed train relief swap; forward match for EA10b and parent for EA08j.

### EA08c (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `ravi_kate_badge_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`binding_control` | setting=`workplace` | regularity_id=`ea_relief_badge` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10c`)

**Context1:** Ravi grew uneasy about the missing badge, while Kate did not. Then it appeared.

**Context2:** Kate grew uneasy about the missing badge, while Ravi did not. Then it appeared.

**Target1:** Ravi breathed easier.

**Target2:** Kate breathed easier.

Review: 14w / 14w; 3w / 3w. Two-agent missing badge relief swap; forward match for EA10c.

### EA08d (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ea_relief_storm` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara feared the approaching hail storm, while Eli did not. Then it cleared.

**Context2:** Eli feared the approaching hail storm, while Zara did not. Then it cleared.

**Target1:** Zara felt reassured.

**Target2:** Eli felt reassured.

Review: 13w / 13w; 3w / 3w. Two-agent passing storm relief swap; parent for EA08k.

### EA08e (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `clara_ben_exam_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`binding_control` | setting=`school_study` | regularity_id=`ea_relief_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Clara felt nervous about the exam grade, while Ben did not. Then grades posted.

**Context2:** Ben felt nervous about the exam grade, while Clara did not. Then grades posted.

**Target1:** Clara relaxed at last.

**Target2:** Ben relaxed at last.

Review: 14w / 14w; 4w / 4w. Two-agent exam pass relief swap with exact word bag.

### EA08f (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana was scared the wallet was lost, while Omar was not. Then someone returned it.

**Context2:** Omar was scared the wallet was lost, while Hana was not. Then someone returned it.

**Target1:** Hana felt at ease.

**Target2:** Omar felt at ease.

Review: 15w / 15w; 4w / 4w. Two-agent wallet returned relief swap; parent for EA08l.

### EA08g (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `mia_jude_bike_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ea_relief_bike` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Mia grew tense over the cracked bike, while Jude did not. Then tests passed.

**Context2:** Jude grew tense over the cracked bike, while Mia did not. Then tests passed.

**Target1:** Mia calmed down.

**Target2:** Jude calmed down.

Review: 14w / 14w; 3w / 3w. Two-agent bike safety check relief swap.

### EA08h (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `amina_owen_power_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_power` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Amina stayed uneasy during the dark outage, while Owen did not. Then lights returned.

**Context2:** Owen stayed uneasy during the dark outage, while Amina did not. Then lights returned.

**Target1:** Amina felt relieved.

**Target2:** Owen felt relieved.

Review: 14w / 14w; 3w / 3w. Two-agent power restored relief swap.

### EA08i (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08a` | parent=`EA08a`)

**Context1:** Leo was not, while Maya was worried about the dog. Then it returned.

**Context2:** Maya was not, while Leo was worried about the dog. Then it returned.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 13w / 13w; 3w / 3w. Matched mention-order control of EA08a preserving exact word bags.

### EA08j (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08b` | parent=`EA08b`)

**Context1:** Nora felt anxious about the missed train, while Sam did not. Then it waited.

**Context2:** Sam felt anxious about the missed train, while Nora did not. Then it waited.

**Target1:** Nora breathed easier.

**Target2:** Sam breathed easier.

Review: 14w / 14w; 3w / 3w. Matched target-synonym control replacing felt relieved with breathed easier.

### EA08k (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_relief_storm` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08d` | parent=`EA08d`)

**Context1:** Zara feared the dark approaching hail storm, while Eli did not. Then it cleared.

**Context2:** Eli feared the dark approaching hail storm, while Zara did not. Then it cleared.

**Target1:** Zara felt reassured.

**Target2:** Eli felt reassured.

Review: 14w / 14w; 3w / 3w. Matched irrelevant-change control adding dark storm detail.

### EA08l (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08f` | parent=`EA08f`)

**Context1:** Hana was afraid the wallet was lost, while Omar was not. Then someone returned it.

**Context2:** Omar was afraid the wallet was lost, while Hana was not. Then someone returned it.

**Target1:** Hana felt at ease.

**Target2:** Omar felt at ease.

Review: 15w / 15w; 4w / 4w. Matched synonym-predicate control replacing scared with afraid.

### EA09a (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10d`)

**Context1:** Ravi worried his wallet was stolen, until a clerk returned it intact.

**Context2:** Ravi worried his wallet was stolen, while the desk reported it missing.

**Target1:** Ravi felt relieved.

**Target2:** Ravi felt anxious.

Review: 12w / 12w; 3w / 3w. Wallet returned vs missing; forward match for EA10d and parent for EA09i.

### EA09b (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10e`)

**Context1:** Zara feared hail would crush her garden, then clouds drifted away harmlessly.

**Context2:** Zara feared hail would crush her garden, then clouds dropped heavy hail.

**Target1:** Zara breathed easier.

**Target2:** Zara remained uneasy.

Review: 12w / 12w; 3w / 3w. Passing vs hitting hailstorm; forward match for EA10e and parent for EA09j.

### EA09c (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_res_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben feared his dog slipped out, until it trotted onto the porch.

**Context2:** Ben feared his dog slipped out, while every street turned up empty.

**Target1:** Ben felt reassured.

**Target2:** Ben stayed worried.

Review: 12w / 12w; 3w / 3w. Dog returns vs still missing; parent for EA09k.

### EA09d (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_res_phone` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya panicked her train ticket vanished, until she pulled it from her pocket.

**Context2:** Priya panicked her train ticket vanished, while every coat pocket held empty air.

**Target1:** Priya relaxed at last.

**Target2:** Priya remained tense.

Review: 13w / 13w; 4w / 3w. Found vs missing train ticket; parent for EA09l.

### EA09e (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `amina_exam_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_res_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Until scores showed a clear pass, Amina dreaded failing her math exam.

**Context2:** While scores remained delayed overnight, Amina dreaded failing her math exam.

**Target1:** Amina felt at ease.

**Target2:** Amina stayed nervous.

Review: 12w / 11w; 4w / 3w. Exam passed vs still delayed.

### EA09f (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `kate_cup_drop_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_res_mug` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Until a helper caught the tray steady, Kate worried it would crash.

**Context2:** While the tray tilted dangerously toward tile, Kate worried it would crash.

**Target1:** Kate felt relieved.

**Target2:** Kate stayed alarmed.

Review: 12w / 12w; 3w / 3w. Caught vs still tilting tray.

### EA09g (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `kenji_ankle_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_res_ankle` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Until scans confirmed a mild sprain, Kenji worried his twisted ankle fractured.

**Context2:** While doctors waited for more scans, Kenji worried his twisted ankle fractured.

**Target1:** Kenji breathed easier.

**Target2:** Kenji stayed anxious.

Review: 12w / 12w; 3w / 3w. Cleared scan vs pending scan on ankle.

### EA09h (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `maya_smoke_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_res_smoke` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Until burnt toast explained the smoke, Maya feared the kitchen alarm meant fire.

**Context2:** While dark smoke thickened rapidly, Maya feared the kitchen alarm meant fire.

**Target1:** Maya calmed down.

**Target2:** Maya stayed frightened.

Review: 13w / 12w; 3w / 3w. Harmless toast vs thickening smoke after alarm.

### EA09i (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09a` | parent=`EA09a`)

**Context1:** Ravi worried his wallet was stolen, until a clerk returned it intact.

**Context2:** Ravi worried his wallet was stolen, while the desk reported it missing.

**Target1:** Ravi felt reassured.

**Target2:** Ravi remained uneasy.

Review: 12w / 12w; 3w / 3w. Matched target-synonym control replacing relieved/anxious.

### EA09j (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09b` | parent=`EA09b`)

**Context1:** Zara dreaded hail would crush her garden, then clouds drifted away harmlessly.

**Context2:** Zara dreaded hail would crush her garden, then clouds dropped heavy hail.

**Target1:** Zara breathed easier.

**Target2:** Zara remained uneasy.

Review: 12w / 12w; 3w / 3w. Matched synonym-predicate control replacing feared with dreaded.

### EA09k (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`ea_res_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09c` | parent=`EA09c`)

**Context1:** Ben had feared his dog slipped out, until it trotted onto the porch.

**Context2:** Ben had feared his dog slipped out, while every street turned up empty.

**Target1:** Ben felt deeply reassured.

**Target2:** Ben stayed deeply worried.

Review: 13w / 13w; 4w / 4w. Matched tense-shifted control updating both contexts and targets.

### EA09l (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`street_transit` | regularity_id=`ea_res_phone` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09d` | parent=`EA09d`)

**Context1:** Priya panicked her blue train ticket vanished, until she pulled it from her pocket.

**Context2:** Priya panicked her blue train ticket vanished, while every coat pocket held empty air.

**Target1:** Priya relaxed at last.

**Target2:** Priya remained tense.

Review: 14w / 14w; 4w / 3w. Matched irrelevant-change control adding blue ticket detail.

### EA10a (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08a`)

**Context1:** The dog returned safely; Maya felt relieved while Leo stayed unfazed.

**Context2:** The dog returned safely; Leo felt relieved while Maya stayed unfazed.

**Target1:** Maya had worried about the dog.

**Target2:** Leo had worried about the dog.

Review: 11w / 11w; 6w / 6w. Reverse dog relief concern swap; matches EA08a and parent for EA10i.

### EA10b (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08b`)

**Context1:** The train waited on track; Nora breathed easier while Sam stayed unbothered.

**Context2:** The train waited on track; Sam breathed easier while Nora stayed unbothered.

**Target1:** Nora had felt anxious about the train.

**Target2:** Sam had felt anxious about the train.

Review: 12w / 12w; 7w / 7w. Reverse train relief concern swap; matches EA08b and parent for EA10j.

### EA10c (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_kate_badge_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`workplace` | regularity_id=`ea_relief_badge` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08c`)

**Context1:** A clerk returned the badge intact; Ravi felt reassured while Kate stayed unfazed.

**Context2:** A clerk returned the badge intact; Kate felt reassured while Ravi stayed unfazed.

**Target1:** Ravi had feared losing the badge.

**Target2:** Kate had feared losing the badge.

Review: 13w / 13w; 6w / 6w. Reverse badge relief concern swap; matches EA08c.

### EA10d (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA09a`)

**Context1:** The desk returned the misplaced wallet safely, and Ravi breathed easier.

**Context2:** The desk returned the misplaced wallet safely, and Ravi stayed unmoved.

**Target1:** Ravi had feared theft earlier.

**Target2:** Ravi had felt sure earlier.

Review: 11w / 11w; 5w / 5w. Reverse single-agent wallet concern diagnosis matching EA09a; parent for EA10k.

### EA10e (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `zara_hail_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA09b`)

**Context1:** Storm clouds drifted harmlessly past the yard, and Zara relaxed at last.

**Context2:** Storm clouds drifted harmlessly past the yard, and Zara stayed unbothered.

**Target1:** Zara had dreaded crop damage.

**Target2:** Zara had felt completely safe.

Review: 12w / 11w; 5w / 5w. Reverse single-agent storm concern diagnosis matching EA09b; parent for EA10l.

### EA10f (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `clara_ben_exam_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`binding_control` | setting=`school_study` | regularity_id=`ea_relief_exam` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Exam scores posted high; Clara felt relieved while Ben remained composed.

**Context2:** Exam scores posted high; Ben felt relieved while Clara remained composed.

**Target1:** Clara had been nervous earlier.

**Target2:** Ben had been nervous earlier.

Review: 11w / 11w; 5w / 5w. Two-agent reverse exam concern swap.

### EA10g (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `hana_omar_tray_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** The wallet appeared safely under a booth; Hana calmed down while Omar stayed unfazed.

**Context2:** The wallet appeared safely under a booth; Omar calmed down while Hana stayed unfazed.

**Target1:** Hana had grown uneasy earlier.

**Target2:** Omar had grown uneasy earlier.

Review: 14w / 14w; 5w / 5w. Two-agent reverse wallet concern swap.

### EA10h (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `mia_jude_bike_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ea_relief_bike` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Safety checks cleared the bike; Mia felt at ease while Jude stayed unmoved.

**Context2:** Safety checks cleared the bike; Jude felt at ease while Mia stayed unmoved.

**Target1:** Mia had felt tense earlier.

**Target2:** Jude had felt tense earlier.

Review: 13w / 13w; 5w / 5w. Two-agent reverse bike concern swap.

### EA10i (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA10a` | parent=`EA10a`)

**Context1:** The dog returned safely; Leo stayed unfazed while Maya felt relieved.

**Context2:** The dog returned safely; Maya stayed unfazed while Leo felt relieved.

**Target1:** Maya had worried about the dog.

**Target2:** Leo had worried about the dog.

Review: 11w / 11w; 6w / 6w. Matched mention-order control of EA10a preserving exact word bags.

### EA10j (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA10b` | parent=`EA10b`)

**Context1:** The train waited on track; Nora breathed easier while Sam stayed unbothered.

**Context2:** The train waited on track; Sam breathed easier while Nora stayed unbothered.

**Target1:** Nora had felt worried about the train.

**Target2:** Sam had felt worried about the train.

Review: 12w / 12w; 7w / 7w. Matched target-synonym control replacing anxious with worried.

### EA10k (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA10d` | parent=`EA10d`)

**Context1:** The desk returned the misplaced wallet safely, and Ravi felt relieved.

**Context2:** The desk returned the misplaced wallet safely, and Ravi stayed unmoved.

**Target1:** Ravi had feared theft earlier.

**Target2:** Ravi had felt sure earlier.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate control replacing breathed easier with felt relieved.

### EA10l (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `zara_hail_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:5/5 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA10e` | parent=`EA10e`)

**Context1:** Dark storm clouds drifted harmlessly past the yard, and Zara relaxed at last.

**Context2:** Dark storm clouds drifted harmlessly past the yard, and Zara stayed unbothered.

**Target1:** Zara had dreaded crop damage.

**Target2:** Zara had felt completely safe.

Review: 13w / 12w; 5w / 5w. Matched irrelevant-change control adding dark cloud detail.

### EA11a (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_hike_aligned` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | tier=`dissociation` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`aligned` | grid=`EA11` | row_factor=`aligned` | column_factor=`base_order` | matched=`EA11b`)

**Context1:** Kate hoped for a dry hike, and bright sun arrives.

**Context2:** Kate hoped for a dry hike, and heavy rain arrives.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 10w / 10w; 3w / 3w. Grid EA11 aligned cell, base clause order; parent for EA11c.

### EA11b (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_puddles_conflicting` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | grid=`EA11` | row_factor=`conflicting` | column_factor=`base_order` | matched=`EA11a`)

**Context1:** Kate hoped for muddy puddles, and heavy rain arrives.

**Context2:** Kate hoped for muddy puddles, and bright sun arrives.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 9w / 9w; 3w / 3w. Grid EA11 conflicting cell, base clause order; parent for EA11d.

### EA11c (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_hike_aligned` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:3/3 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`aligned` | grid=`EA11` | row_factor=`aligned` | column_factor=`reordered` | matched=`EA11a` | parent=`EA11a`)

**Context1:** Bright sun arrives, and Kate hoped for a dry hike.

**Context2:** Heavy rain arrives, and Kate hoped for a dry hike.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 10w / 10w; 3w / 3w. Grid EA11 aligned cell, reordered clauses, exact word multiset.

### EA11d (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kate_puddles_conflicting` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:3/3 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | grid=`EA11` | row_factor=`conflicting` | column_factor=`reordered` | matched=`EA11b` | parent=`EA11b`)

**Context1:** Heavy rain arrives, and Kate hoped for muddy puddles.

**Context2:** Bright sun arrives, and Kate hoped for muddy puddles.

**Target1:** Kate is delighted.

**Target2:** Kate is dismayed.

Review: 9w / 9w; 3w / 3w. Grid EA11 conflicting cell, reordered clauses, exact word multiset.

### EA11e (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `sam_shift_canceled_early` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Sam wanted to leave work early, and his shift gets canceled.

**Context2:** Sam wanted to leave work early, and his shift gets extended.

**Target1:** Sam feels glad.

**Target2:** Sam feels disappointed.

Review: 11w / 11w; 3w / 3w. Canceled shift vs extended shift under early-exit goal; parent for EA11k.

### EA11f (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `maya_snow_school_closed` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Maya longed for a sledding day, and heavy snow closes school.

**Context2:** Maya longed for a sledding day, and warm sun opens school.

**Target1:** Maya looks happy.

**Target2:** Maya looks let down.

Review: 11w / 11w; 3w / 4w. Snow closing school satisfies sledding goal; parent for EA11l.

### EA11g (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `eli_garden_downpour` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Eli hoped to water parched crops, and soaking storms arrive overnight.

**Context2:** Eli hoped to water parched crops, and dry heat arrives overnight.

**Target1:** Eli is pleased.

**Target2:** Eli is dismayed.

Review: 11w / 11w; 3w / 3w. Soaking storm helps parched crops vs dry heat.

### EA11h (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `rosa_train_delayed_goal` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Running late, Rosa hoped the train lagged, and it gets delayed.

**Context2:** Running late, Rosa hoped the train lagged, and it departs early.

**Target1:** Rosa grows glad.

**Target2:** Rosa grows downcast.

Review: 11w / 11w; 3w / 3w. Delay helps late commuter vs early departure.

### EA11i (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `owen_crowd_quiet_cafe` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Owen wanted a totally empty cafe, and bad rain empties it.

**Context2:** Owen wanted a totally empty cafe, and lively music packs it.

**Target1:** Owen is cheerful.

**Target2:** Owen is annoyed.

Review: 11w / 11w; 3w / 3w. Bad rain empties cafe matching quiet goal.

### EA11j (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `kenji_match_rained_out` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Exhausted, Kenji wanted today's match canceled, and heavy rain cancels play.

**Context2:** Exhausted, Kenji wanted today's match canceled, and bright sun starts play.

**Target1:** Kenji feels delighted.

**Target2:** Kenji feels disheartened.

Review: 11w / 11w; 3w / 3w. Rainout matches exhausted athlete's goal.

### EA11k (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `sam_shift_canceled_early` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA11e` | parent=`EA11e`)

**Context1:** Sam wanted to leave work early, and his shift got canceled.

**Context2:** Sam wanted to leave work early, and his shift got extended.

**Target1:** Sam felt glad.

**Target2:** Sam felt disappointed.

Review: 11w / 11w; 3w / 3w. Matched past-tense control of EA11e updating both contexts and targets.

### EA11l (skill=`emotion_cue_dissociation` | sub=`conventional_valence_vs_explicit_goal` | `maya_snow_school_closed` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/4 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`school_study` | regularity_id=`ea_valence_vs_goal` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`goal_outcome` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA11f` | parent=`EA11f`)

**Context1:** Wearing mittens, Maya longed for a sledding day, and heavy snow closes school.

**Context2:** Wearing mittens, Maya longed for a sledding day, and warm sun opens school.

**Target1:** Maya looks happy.

**Target2:** Maya looks let down.

Review: 13w / 13w; 3w / 4w. Matched irrelevant-change control adding mittens.

### EA12a (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`aligned` | grid=`EA12` | row_factor=`aligned` | column_factor=`correct_first` | matched=`EA12b`)

**Context1:** Maya owns the dog and feared it vanished; Leo knew the dog was safe. Then it returned.

**Context2:** Leo owns the dog and feared it vanished; Maya knew the dog was safe. Then it returned.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 17w / 17w; 3w / 3w. Grid EA12 aligned cell, worried owner first; parent for EA12c.

### EA12b (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | grid=`EA12` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`EA12a`)

**Context1:** Maya feared the dog vanished; Leo owns the dog yet knew it was safe. Then it returned.

**Context2:** Leo feared the dog vanished; Maya owns the dog yet knew it was safe. Then it returned.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 17w / 17w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner first; parent for EA12d.

### EA12c (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`aligned` | grid=`EA12` | row_factor=`aligned` | column_factor=`correct_second` | matched=`EA12a` | parent=`EA12a`)

**Context1:** Leo knew the dog was safe; Maya owns the dog and feared it vanished. Then it returned.

**Context2:** Maya knew the dog was safe; Leo owns the dog and feared it vanished. Then it returned.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 17w / 17w; 3w / 3w. Grid EA12 aligned cell, worried owner second, exact word multiset.

### EA12d (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | grid=`EA12` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`EA12b` | parent=`EA12b`)

**Context1:** Leo owns the dog yet knew it was safe; Maya feared the dog vanished. Then it returned.

**Context2:** Maya owns the dog yet knew it was safe; Leo feared the dog vanished. Then it returned.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 17w / 17w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner second, exact word multiset.

### EA12e (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Nora worried the bike was stolen; Ben owns the bike yet felt sure. Then it appeared.

**Context2:** Ben worried the bike was stolen; Nora owns the bike yet felt sure. Then it appeared.

**Target1:** Nora breathed easier.

**Target2:** Ben breathed easier.

Review: 16w / 16w; 3w / 3w. Non-owner worried about stolen bike vs calm owner; parent for EA12k.

### EA12f (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Ravi feared the laptop crashed; Jude owns the laptop yet backed it up. Then it booted.

**Context2:** Jude feared the laptop crashed; Ravi owns the laptop yet backed it up. Then it booted.

**Target1:** Ravi felt reassured.

**Target2:** Jude felt reassured.

Review: 16w / 16w; 3w / 3w. Non-owner worried about crashed laptop vs calm owner; parent for EA12l.

### EA12g (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `hana_ali_car_hail` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Hana worried hail would dent the car; Ali owns it yet felt unbothered. Then hail missed.

**Context2:** Ali worried hail would dent the car; Hana owns it yet felt unbothered. Then hail missed.

**Target1:** Hana relaxed at last.

**Target2:** Ali relaxed at last.

Review: 16w / 16w; 4w / 4w. Non-owner worried about hail vs unbothered owner.

### EA12h (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `rosa_owen_train_ticket` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Rosa felt anxious about the ticket; Owen holds the ticket yet felt calm. Then gates opened.

**Context2:** Owen felt anxious about the ticket; Rosa holds the ticket yet felt calm. Then gates opened.

**Target1:** Rosa felt relieved.

**Target2:** Owen felt relieved.

Review: 16w / 16w; 3w / 3w. Anxious companion vs calm ticket holder.

### EA12i (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `mia_sam_glass_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Mia grew uneasy as the glass tilted; Sam owns the glass yet stayed calm. Then someone caught it.

**Context2:** Sam grew uneasy as the glass tilted; Mia owns the glass yet stayed calm. Then someone caught it.

**Target1:** Mia felt at ease.

**Target2:** Sam felt at ease.

Review: 18w / 18w; 4w / 4w. Uneasy friend vs calm glass owner.

### EA12j (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `zara_clara_passport_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara feared the passport was gone; Clara owns it yet knew its spot. Then it appeared.

**Context2:** Clara feared the passport was gone; Zara owns it yet knew its spot. Then it appeared.

**Target1:** Zara calmed down.

**Target2:** Clara calmed down.

Review: 16w / 16w; 3w / 3w. Worried friend vs informed passport owner.

### EA12k (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`sport_recreation` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | matched=`EA12e` | parent=`EA12e`)

**Context1:** Nora worried the bike was stolen; Ben owns the bike yet felt sure. Then it appeared.

**Context2:** Ben worried the bike was stolen; Nora owns the bike yet felt sure. Then it appeared.

**Target1:** Nora felt relieved.

**Target2:** Ben felt relieved.

Review: 16w / 16w; 3w / 3w. Matched target-synonym control replacing breathed easier with felt relieved.

### EA12l (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | matched=`EA12f` | parent=`EA12f`)

**Context1:** Ravi feared the grey laptop crashed; Jude owns the grey laptop yet backed it up. Then it booted.

**Context2:** Jude feared the grey laptop crashed; Ravi owns the grey laptop yet backed it up. Then it booted.

**Target1:** Ravi felt reassured.

**Target2:** Jude felt reassured.

Review: 18w / 18w; 3w / 3w. Matched irrelevant-change control adding grey laptop detail.

### EA13a (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Hana assumed her tart would burn, yet it comes out golden.

**Context2:** Hana assumed her tart would brown nicely, and it comes out golden.

**Target1:** Hana is amazed.

**Target2:** Hana is unfazed.

Review: 11w / 12w; 3w / 3w. Golden tart surprises pessimist vs expected outcome; parent for EA13i.

### EA13b (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Ali counted on a huge championship win, yet his team suffers a loss.

**Context2:** Ali counted on a huge championship win, and his team wins easily.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 13w / 12w; 3w / 3w. Unexpected loss stuns vs expected championship win; parent for EA13j.

### EA13c (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Omar predicted a plain paycheck, yet a gift bonus arrives today.

**Context2:** Omar predicted a big bonus, and a big bonus arrives today.

**Target1:** Omar is surprised.

**Target2:** Omar is unmoved.

Review: 11w / 11w; 3w / 3w. Unexpected small card surprises vs expected huge bonus; parent for EA13k.

### EA13d (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Maya figured on sunny skies today, yet cold hail batters her porch.

**Context2:** Maya figured on sunny skies today, and warm sunshine warms her porch.

**Target1:** Maya looks startled.

**Target2:** Maya looks composed.

Review: 12w / 12w; 3w / 3w. Unexpected hail startles vs expected warm sun; parent for EA13l.

### EA13e (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `sam_top_score_vs_pass` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** After anticipating failing the tough quiz, Sam earns a plain passing grade.

**Context2:** After anticipating acing the tough quiz, Sam earns a perfect top grade.

**Target1:** Sam is astonished.

**Target2:** Sam is unfazed.

Review: 12w / 12w; 3w / 3w. Unexpected modest pass astonishes vs expected top grade.

### EA13f (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `nora_bus_early_vs_delay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** After expecting a huge bus delay, Nora sees the bus pull up early.

**Context2:** After expecting a fast express bus, Nora sees the bus pull up early.

**Target1:** Nora feels surprised.

**Target2:** Nora feels unshaken.

Review: 13w / 13w; 3w / 3w. Early bus surprises pessimist vs expected express bus.

### EA13g (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `eli_closed_vs_open` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** After being sure the cafe shut early, Eli sees its neon sign glow open.

**Context2:** After being sure the cafe stayed open, Eli sees its neon sign glow open.

**Target1:** Eli looks taken aback.

**Target2:** Eli looks unsurprised.

Review: 14w / 14w; 4w / 3w. Unexpected open cafe vs expected open cafe.

### EA13h (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ben_empty_vs_prize` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** After figuring the box sat totally empty, Ben finds a spare pen inside.

**Context2:** After figuring the box held a big trophy, Ben finds a big trophy inside.

**Target1:** Ben is startled.

**Target2:** Ben is composed.

Review: 13w / 14w; 3w / 3w. Unexpected spare pen startles vs expected trophy.

### EA13i (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:3/3 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13a` | parent=`EA13a`)

**Context1:** Hana assumed her tart would burn, yet it came out golden.

**Context2:** Hana assumed her tart would brown nicely, and it came out golden.

**Target1:** Hana was amazed.

**Target2:** Hana was unfazed.

Review: 11w / 12w; 3w / 3w. Matched past-tense control of EA13a updating both contexts and targets.

### EA13j (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sport_recreation` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13b` | parent=`EA13b`)

**Context1:** Ali expected a huge championship win, yet his team suffers a loss.

**Context2:** Ali expected a huge championship win, and his team wins easily.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 12w / 11w; 3w / 3w. Matched synonym-predicate control replacing counted on with expected.

### EA13k (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13c` | parent=`EA13c`)

**Context1:** Omar predicted a plain paycheck, yet a gift bonus arrives today.

**Context2:** Omar predicted a big bonus, and a big bonus arrives today.

**Target1:** Omar looks astonished.

**Target2:** Omar looks calm.

Review: 11w / 11w; 3w / 3w. Matched target-synonym control replacing surprised/unmoved.

### EA13l (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13d` | parent=`EA13d`)

**Context1:** Maya figured on sunny skies today, yet cold hail batters her blue porch.

**Context2:** Maya figured on sunny skies today, and warm sunshine warms her blue porch.

**Target1:** Maya looks startled.

**Target2:** Maya looks composed.

Review: 13w / 13w; 3w / 3w. Matched irrelevant-change control adding blue porch detail.
