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

**Context1:** Soup pours from the thermos. Maya assumed the thermos held tea, while Leo expected soup.

**Context2:** Soup pours from the thermos. Leo assumed the thermos held tea, while Maya expected soup.

**Target1:** Maya looks surprised.

**Target2:** Leo looks surprised.

Review: 15w / 15w; 3w / 3w. Opening outcome for two-agent thermos swap with full clauses; forward match for EA06a and parent for EA04i.

### EA04b (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `sam_bus_early` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam counted on the bus arriving late. Moments later, it pulls up early.

**Context2:** Sam counted on the bus arriving early. Moments later, it pulls up early.

**Target1:** Sam is startled.

**Target2:** Sam is unfazed.

Review: 13w / 13w; 3w / 3w. Early bus surprises vs matches expectation; parent for EA04j.

### EA04c (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `rosa_blue_wall_paint` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_exp_paint` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa predicted the lobby wall would stay beige. When she arrives, the wall is green.

**Context2:** Rosa predicted the lobby wall would turn green. When she arrives, the wall is green.

**Target1:** Rosa looks taken aback.

**Target2:** Rosa looks unmoved.

Review: 15w / 15w; 4w / 3w. Green lobby wall violates vs matches prediction with symmetric When framing.

### EA04d (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `jude_kate_lunch_menu` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate expected rice at noon, while Jude anticipated pasta. Once lunch arrives, rice fills the plates.

**Context2:** Jude expected rice at noon, while Kate anticipated pasta. Once lunch arrives, rice fills the plates.

**Target1:** Jude is amazed.

**Target2:** Kate is amazed.

Review: 16w / 16w; 3w / 3w. Two-agent cafe lunch swap with Once closer and balanced mention order; parent for EA04k.

### EA04e (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `owen_class_guest` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_exp_guest` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen was sure the history teacher would lecture. Once class begins, a guest speaker enters.

**Context2:** Owen was sure a guest speaker would lecture. Once class begins, a guest speaker enters.

**Target1:** Owen appears astonished.

**Target2:** Owen appears composed.

Review: 15w / 15w; 3w / 3w. Unexpected vs expected classroom guest speaker with symmetric Once framing.

### EA04f (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `hana_court_surface` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_exp_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana sees crews setting the tennis nets outdoors. Earlier, she figured the match would be played indoors.

**Context2:** Hana sees crews setting the tennis nets outdoors. Earlier, she figured the match would be played outdoors.

**Target1:** Hana feels surprised.

**Target2:** Hana feels unfazed.

Review: 17w / 17w; 3w / 3w. Opening direct observation for outdoor vs expected indoor court setup; parent for EA04l.

### EA04g (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `eli_zara_parcel` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_exp_parcel` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli guessed books filled the parcel, whereas Zara predicted shoes. When they open it, shoes sit inside.

**Context2:** Zara guessed books filled the parcel, whereas Eli predicted shoes. When they open it, shoes sit inside.

**Target1:** Eli looks startled.

**Target2:** Zara looks startled.

Review: 17w / 17w; 3w / 3w. Two-agent parcel contents swap with When closer.

### EA04h (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `ravi_trail_turn` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_exp_trail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After anticipating a dry dirt trail, Ravi finds gravel covers every mile.

**Context2:** After anticipating a wide gravel trail, Ravi finds gravel covers every mile.

**Target1:** Ravi is surprised.

**Target2:** Ravi is unsurprised.

Review: 12w / 12w; 3w / 3w. Gravel trail vs expected dirt trail.

### EA04i (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `maya_leo_thermos` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_exp_thermos` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA04a` | parent=`EA04a`)

**Context1:** Soup pours from the thermos. Leo expected soup, while Maya assumed the thermos held tea.

**Context2:** Soup pours from the thermos. Maya expected soup, while Leo assumed the thermos held tea.

**Target1:** Maya looks surprised.

**Target2:** Leo looks surprised.

Review: 15w / 15w; 3w / 3w. Matched mention-order control of EA04a preserving exact word bags and full grammatical clauses.

### EA04j (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `sam_bus_early` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`ea_exp_bus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA04b` | parent=`EA04b`)

**Context1:** Sam counted on the bus arriving late. Moments later, it pulled up early.

**Context2:** Sam counted on the bus arriving early. Moments later, it pulled up early.

**Target1:** Sam was startled.

**Target2:** Sam was unfazed.

Review: 13w / 13w; 3w / 3w. Matched past-tense control of EA04b updating both contexts and targets.

### EA04k (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `jude_kate_lunch_menu` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`shop_cafe` | regularity_id=`ea_exp_menu` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA04d` | parent=`EA04d`)

**Context1:** Kate expected rice at noon, while Jude anticipated pasta. Once lunch arrives, rice fills the plates.

**Context2:** Jude expected rice at noon, while Kate anticipated pasta. Once lunch arrives, rice fills the plates.

**Target1:** Jude looks astonished.

**Target2:** Kate looks astonished.

Review: 16w / 16w; 3w / 3w. Matched target-synonym control replacing amazed with astonished.

### EA04l (skill=`expectation_and_surprise` | sub=`neutral_expectation_violation` | `hana_court_surface` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`sport_recreation` | regularity_id=`ea_exp_court` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA04f` | parent=`EA04f`)

**Context1:** Hana sees crews setting the blue tennis nets outdoors. Earlier, she figured the match would be played indoors.

**Context2:** Hana sees crews setting the blue tennis nets outdoors. Earlier, she figured the match would be played outdoors.

**Target1:** Hana feels surprised.

**Target2:** Hana feels unfazed.

Review: 18w / 18w; 3w / 3w. Matched irrelevant-change control adding blue net detail.

### EA05a (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06b`)

**Context1:** Clara figured on a low quiz grade. When grades post, she sees she placed first in class.

**Context2:** Clara figured on a top quiz grade. When grades post, she sees she placed first in class.

**Target1:** Clara is astonished.

**Target2:** Clara is unsurprised.

Review: 17w / 17w; 3w / 3w. Pleasant surprise on top quiz grade with symmetric When framing; forward match for EA06b and parent for EA05i.

### EA05b (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ali_court_loss` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA06c`)

**Context1:** Ali expected an easy win today. When the match ends, his team has lost badly.

**Context2:** Ali expected a tough loss today. When the match ends, his team has lost badly.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 15w / 15w; 3w / 3w. Unpleasant surprise on court loss with symmetric When framing; forward match for EA06c and parent for EA05j.

### EA05c (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/19, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Omar opens his paycheck and sees a huge bonus. Earlier, he assumed his pay would be standard.

**Context2:** Omar opens his paycheck and sees a huge bonus. Earlier, he assumed his pay would include a huge bonus.

**Target1:** Omar is amazed.

**Target2:** Omar is unsurprised.

Review: 17w / 19w; 3w / 3w. Opening direct observation for pleasant surprise on paycheck bonus; parent for EA05k.

### EA05d (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_exp_closed` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya was sure her favorite bakery was open. When she walks past, locked shutters greet her.

**Context2:** Priya was sure her favorite bakery was closed. When she walks past, locked shutters greet her.

**Target1:** Priya looks taken aback.

**Target2:** Priya looks unfazed.

Review: 16w / 16w; 4w / 3w. Unpleasant surprise at locked bakery with symmetric When framing; parent for EA05l.

### EA05e (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `leo_hike_sunshine` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_exp_sun` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After predicting harsh rain on the ridge, Leo finds bright sun warming the trail.

**Context2:** After predicting bright sun on the ridge, Leo finds bright sun warming the trail.

**Target1:** Leo is surprised.

**Target2:** Leo is unsurprised.

Review: 14w / 14w; 3w / 3w. Pleasant surprise on sunny hike.

### EA05f (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `mia_train_delayed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_exp_delay` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After anticipating a punctual ride, Mia sees the board post a long delay.

**Context2:** After anticipating a long delay, Mia sees the board post a long delay.

**Target1:** Mia looks startled.

**Target2:** Mia looks unshaken.

Review: 13w / 13w; 3w / 3w. Unpleasant surprise on posted train delay.

### EA05g (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `nora_raffle_win` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_exp_raffle` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora expected her raffle ticket to lose. Moments later, her name is called for first prize.

**Context2:** Nora expected her raffle ticket to win. Moments later, her name is called for first prize.

**Target1:** Nora is stunned.

**Target2:** Nora is unsurprised.

Review: 16w / 16w; 3w / 3w. Pleasant surprise on raffle win with symmetric framing.

### EA05h (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ben_pie_burnt` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_exp_pie` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** When Ben opens the oven, the pie crust is burnt black. Earlier, he expected a golden crust.

**Context2:** When Ben opens the oven, the pie crust is burnt black. Earlier, he expected a burnt crust.

**Target1:** Ben looks surprised.

**Target2:** Ben looks unsurprised.

Review: 17w / 17w; 3w / 3w. Opening direct observation for unpleasant surprise on burnt pie.

### EA05i (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `clara_top_quiz_grade` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`ea_exp_grade` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05a` | parent=`EA05a`)

**Context1:** Clara figured on a low quiz grade. When grades posted, she saw she placed first in class.

**Context2:** Clara figured on a top quiz grade. When grades posted, she saw she placed first in class.

**Target1:** Clara was astonished.

**Target2:** Clara was unsurprised.

Review: 17w / 17w; 3w / 3w. Matched past-tense control of EA05a updating both contexts and targets.

### EA05j (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `ali_court_loss` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | control=`target_form` | target_form=`negated` | setting=`sport_recreation` | regularity_id=`ea_exp_loss` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05b` | parent=`EA05b`)

**Context1:** Ali expected an easy win today. When the match ends, his team has lost badly.

**Context2:** Ali expected a tough loss today. When the match ends, his team has lost badly.

**Target1:** Ali is not unsurprised.

**Target2:** Ali is not stunned.

Review: 15w / 15w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA05k (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `omar_bonus_pay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/19, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_exp_bonus` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05c` | parent=`EA05c`)

**Context1:** Omar opens his paycheck and sees a huge bonus. Earlier, he believed his pay would be standard.

**Context2:** Omar opens his paycheck and sees a huge bonus. Earlier, he believed his pay would include a huge bonus.

**Target1:** Omar is amazed.

**Target2:** Omar is unsurprised.

Review: 17w / 19w; 3w / 3w. Matched synonym-predicate control replacing assumed with believed.

### EA05l (skill=`expectation_and_surprise` | sub=`pleasant_and_unpleasant_surprise` | `priya_cafe_closed` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/3 | control=`irrelevant_change` | irrelevant_change=`weather_detail` | setting=`shop_cafe` | regularity_id=`ea_exp_closed` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA05d` | parent=`EA05d`)

**Context1:** Priya was sure her favorite bakery was open. Walking past under pale clouds, she sees locked shutters.

**Context2:** Priya was sure her favorite bakery was closed. Walking past under pale clouds, she sees locked shutters.

**Target1:** Priya looks taken aback.

**Target2:** Priya looks unfazed.

Review: 17w / 17w; 4w / 3w. Matched irrelevant-change control adding pale clouds.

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

### EA07a (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `hana_snake_vs_hose` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_threat_snake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana steps inches from a hissing snake.

**Context2:** Hana steps inches from a garden hose.

**Target1:** Hana feels alarmed.

**Target2:** Hana stays calm.

Review: 7w / 7w; 3w / 3w. Hissing snake vs garden hose; parent for EA07i.

### EA07b (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `jude_toaster_sparks` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_threat_fire` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sparks shoot from the toaster beside Jude.

**Context2:** Toast pops from the toaster beside Jude.

**Target1:** Jude becomes frightened.

**Target2:** Jude remains relaxed.

Review: 7w / 7w; 3w / 3w. Toaster sparks vs toast; parent for EA07j.

### EA07c (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `ali_stray_dog` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:6/6, T:3/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_threat_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A growling dog lunges toward Ali.

**Context2:** A wagging puppy trots toward Ali.

**Target1:** Ali grows afraid.

**Target2:** Ali stays at ease.

Review: 6w / 6w; 3w / 4w. Growling dog vs wagging puppy.

### EA07d (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `kate_cracking_ice` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_threat_ice` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Thin pond ice cracks sharply beneath Kate's skates far from shore.

**Context2:** Solid rink ice holds smoothly beneath Kate's skates near the wall.

**Target1:** Kate is scared.

**Target2:** Kate is composed.

Review: 11w / 11w; 3w / 3w. Cracking thin ice vs solid rink ice; parent for EA07k.

### EA07e (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `owen_glass_fall` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_threat_shelf` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A glass shelf cracks above Owen's cafe seat.

**Context2:** A wood shelf rests above Owen's cafe seat.

**Target1:** Owen feels uneasy.

**Target2:** Owen feels steady.

Review: 8w / 8w; 3w / 3w. Cracking glass shelf vs wood shelf.

### EA07f (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `rosa_car_swerve` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_threat_car` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A speeding truck skids sideways across the wet crosswalk near Rosa.

**Context2:** A parked truck sits still beside the dry crosswalk near Rosa.

**Target1:** Rosa looks panicked.

**Target2:** Rosa looks unworried.

Review: 11w / 11w; 3w / 3w. Skidding vs parked truck near crosswalk.

### EA07g (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `priya_stage_speech_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_threat_social_stage` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Onstage before a packed hall, Priya drops her speech cards.

**Context2:** Backstage beside a friend, Priya holds her speech cards.

**Target1:** Priya becomes nervous.

**Target2:** Priya remains calm.

Review: 10w / 9w; 3w / 3w. Social/performance fear dropping cards onstage vs backstage beside a friend; parent for EA07l.

### EA07h (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `amina_boss_review_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_threat_social_work` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** During a tense firing review with a frowning boss, Amina sits alone.

**Context2:** During a warm coffee chat with a friendly coworker, Amina sits alone.

**Target1:** Amina feels anxious.

**Target2:** Amina feels relaxed.

Review: 12w / 12w; 3w / 3w. Social evaluation fear vs warm coffee chat.

### EA07i (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `hana_snake_vs_hose` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:3/3 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`ea_threat_snake` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07a` | parent=`EA07a`)

**Context1:** Hana stepped inches from a hissing snake.

**Context2:** Hana stepped inches from a garden hose.

**Target1:** Hana felt alarmed.

**Target2:** Hana stayed calm.

Review: 7w / 7w; 3w / 3w. Matched past-tense control of EA07a updating both contexts and targets.

### EA07j (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `jude_toaster_sparks` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:4/4 | control=`target_form` | target_form=`negated` | setting=`household` | regularity_id=`ea_threat_fire` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07b` | parent=`EA07b`)

**Context1:** Sparks shoot from the toaster beside Jude.

**Context2:** Toast pops from the toaster beside Jude.

**Target1:** Jude is not relaxed.

**Target2:** Jude is not frightened.

Review: 7w / 7w; 4w / 4w. Matched negated-target control with zero negation words in either context.

### EA07k (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `kate_cracking_ice` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`sport_recreation` | regularity_id=`ea_threat_ice` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07d` | parent=`EA07d`)

**Context1:** Far from shore, thin pond ice cracks sharply beneath Kate's skates.

**Context2:** Near the wall, solid rink ice holds smoothly beneath Kate's skates.

**Target1:** Kate is scared.

**Target2:** Kate is composed.

Review: 11w / 11w; 3w / 3w. Matched clause-order control of EA07d preserving exact word bags.

### EA07l (skill=`threat_fear_and_relief` | sub=`perceived_threat_and_fear` | `priya_stage_speech_social` | design=`threat_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:3/3 | control=`irrelevant_change` | irrelevant_change=`clothing_detail` | setting=`school_study` | regularity_id=`ea_threat_social_stage` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA07g` | parent=`EA07g`)

**Context1:** Onstage in glasses before a packed hall, Priya drops her speech cards.

**Context2:** Backstage in glasses beside a friend, Priya holds her speech cards.

**Target1:** Priya becomes nervous.

**Target2:** Priya remains calm.

Review: 12w / 11w; 3w / 3w. Matched irrelevant-change control adding glasses.

### EA08a (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10a`)

**Context1:** Maya worried the dog was lost, while Leo stayed calm. Soon the dog trotted home.

**Context2:** Leo worried the dog was lost, while Maya stayed calm. Soon the dog trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 15w / 15w; 3w / 3w. Two-agent dog relief swap with full predicates; forward match for EA10a and parent for EA08i.

### EA08b (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10b`)

**Context1:** The train waited at the platform. Nora had feared missing it, while Sam never worried.

**Context2:** The train waited at the platform. Sam had feared missing it, while Nora never worried.

**Target1:** Nora felt relieved.

**Target2:** Sam felt relieved.

Review: 15w / 15w; 3w / 3w. Opening safe outcome for waiting train relief swap; forward match for EA10b and parent for EA08j.

### EA08c (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `ravi_kate_badge_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`binding_control` | setting=`workplace` | regularity_id=`ea_relief_badge` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10c`)

**Context1:** Kate stayed unbothered about the missing badge; Ravi felt uneasy. Once the badge turned up, the search ended.

**Context2:** Ravi stayed unbothered about the missing badge; Kate felt uneasy. Once the badge turned up, the search ended.

**Target1:** Ravi felt relieved.

**Target2:** Kate felt relieved.

Review: 18w / 18w; 3w / 3w. Two-agent missing badge relief swap with Once closer; forward match for EA10c.

### EA08d (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`ea_relief_storm` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara feared the approaching hailstorm, while Eli remained unconcerned. After the clouds cleared, the sky turned bright.

**Context2:** Eli feared the approaching hailstorm, while Zara remained unconcerned. After the clouds cleared, the sky turned bright.

**Target1:** Zara felt reassured.

**Target2:** Eli felt reassured.

Review: 17w / 17w; 3w / 3w. Two-agent passing hailstorm relief swap with After closer; parent for EA08k.

### EA08e (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `clara_ben_exam_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/4 | tier=`binding_control` | setting=`school_study` | regularity_id=`ea_relief_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** The exam grades came back high. Ben had felt confident, whereas Clara had been nervous about failing.

**Context2:** The exam grades came back high. Clara had felt confident, whereas Ben had been nervous about failing.

**Target1:** Clara relaxed at last.

**Target2:** Ben relaxed at last.

Review: 17w / 17w; 4w / 4w. Opening safe outcome for high exam grades relief swap with exact word bag.

### EA08f (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana was scared the wallet was lost, while Omar stayed calm. Moments later, a server brought it back.

**Context2:** Omar was scared the wallet was lost, while Hana stayed calm. Moments later, a server brought it back.

**Target1:** Hana exhaled in relief.

**Target2:** Omar exhaled in relief.

Review: 18w / 18w; 4w / 4w. Two-agent wallet returned relief swap; parent for EA08l.

### EA08g (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `mia_jude_bike_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ea_relief_bike` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Jude stayed calm, whereas Mia feared the bike frame was cracked. Once a mechanic cleared it, practice began.

**Context2:** Mia stayed calm, whereas Jude feared the bike frame was cracked. Once a mechanic cleared it, practice began.

**Target1:** Mia calmed down.

**Target2:** Jude calmed down.

Review: 18w / 18w; 3w / 3w. Two-agent bike inspection relief swap with Once closer.

### EA08h (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `amina_owen_power_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_power` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Owen stayed relaxed during the power outage; Amina felt uneasy. When the lights came back on, dinner resumed.

**Context2:** Amina stayed relaxed during the power outage; Owen felt uneasy. When the lights came back on, dinner resumed.

**Target1:** Amina felt relieved.

**Target2:** Owen felt relieved.

Review: 18w / 18w; 3w / 3w. Two-agent power restored relief swap with When closer.

### EA08i (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `maya_leo_dog_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08a` | parent=`EA08a`)

**Context1:** Leo stayed calm, while Maya worried the dog was lost. Soon the dog trotted home.

**Context2:** Maya stayed calm, while Leo worried the dog was lost. Soon the dog trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 15w / 15w; 3w / 3w. Matched mention-order control of EA08a preserving exact word bags and grammatical clauses.

### EA08j (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `nora_sam_train_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08b` | parent=`EA08b`)

**Context1:** The train waited at the platform. Nora had feared missing it, while Sam never worried.

**Context2:** The train waited at the platform. Sam had feared missing it, while Nora never worried.

**Target1:** Nora breathed easier.

**Target2:** Sam breathed easier.

Review: 15w / 15w; 3w / 3w. Matched target-synonym control replacing felt relieved with breathed easier.

### EA08k (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `zara_eli_storm_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_relief_storm` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08d` | parent=`EA08d`)

**Context1:** Zara feared the approaching hailstorm, while Eli remained unconcerned. After the grey clouds cleared, the sky turned bright.

**Context2:** Eli feared the approaching hailstorm, while Zara remained unconcerned. After the grey clouds cleared, the sky turned bright.

**Target1:** Zara felt reassured.

**Target2:** Eli felt reassured.

Review: 18w / 18w; 3w / 3w. Matched irrelevant-change control adding grey clouds detail.

### EA08l (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_concern` | `hana_omar_cafe_relief` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA08f` | parent=`EA08f`)

**Context1:** Hana was afraid the wallet was lost, while Omar stayed calm. Moments later, a server brought it back.

**Context2:** Omar was afraid the wallet was lost, while Hana stayed calm. Moments later, a server brought it back.

**Target1:** Hana exhaled in relief.

**Target2:** Omar exhaled in relief.

Review: 18w / 18w; 4w / 4w. Matched synonym-predicate control replacing scared with afraid.

### EA09a (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10d`)

**Context1:** Ravi worried his wallet was stolen. Minutes later, a clerk returned it intact.

**Context2:** Ravi worried his wallet was stolen. Minutes later, a clerk reported finding nothing.

**Target1:** Ravi felt relieved.

**Target2:** Ravi felt anxious.

Review: 13w / 13w; 3w / 3w. Wallet returned vs nothing found with symmetric framing; forward match for EA10d and parent for EA09i.

### EA09b (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA10e`)

**Context1:** Zara feared hail would crush her garden. Soon the clouds drifted away harmlessly.

**Context2:** Zara feared hail would crush her garden. Soon the clouds dropped heavy hail.

**Target1:** Zara breathed easier.

**Target2:** Zara remained uneasy.

Review: 13w / 13w; 3w / 3w. Passing vs hitting hailstorm; forward match for EA10e and parent for EA09j.

### EA09c (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_res_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben fears his dog slipped out. When he checks the porch, he spots it sleeping there.

**Context2:** Ben fears his dog slipped out. When he checks the porch, he sees an empty yard.

**Target1:** Ben feels reassured.

**Target2:** Ben stays worried.

Review: 16w / 16w; 3w / 3w. Dog found vs empty yard with When framing; parent for EA09k.

### EA09d (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:4/3 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`ea_res_phone` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya worried her train ticket was gone. When she checked her coat pocket, she pulled it out.

**Context2:** Priya worried her train ticket was gone. When she checked her coat pocket, it was empty.

**Target1:** Priya relaxed at last.

**Target2:** Priya remained tense.

Review: 17w / 16w; 4w / 3w. Found vs missing train ticket with When framing; parent for EA09l.

### EA09e (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `amina_exam_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`ea_res_exam` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina's math results showed she passed. Earlier, she had dreaded failing the exam.

**Context2:** Amina's math results were delayed overnight. Earlier, she had dreaded failing the exam.

**Target1:** Amina felt relieved.

**Target2:** Amina stayed nervous.

Review: 13w / 13w; 3w / 3w. Opening outcome for exam passed vs still delayed.

### EA09f (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `kate_cup_drop_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:3/3 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`ea_res_mug` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** After the tray tipped, Kate worried it would crash; a coworker caught it in time.

**Context2:** After the tray tipped, Kate worried it would crash; the tray kept sliding toward the edge.

**Target1:** Kate felt relieved.

**Target2:** Kate stayed alarmed.

Review: 15w / 16w; 3w / 3w. Caught vs still sliding tray with After opener.

### EA09g (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `kenji_ankle_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`ea_res_ankle` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji worried his twisted ankle was broken. When the clinic called, the nurse said scans showed a mild sprain.

**Context2:** Kenji worried his twisted ankle was broken. When the clinic called, the nurse said doctors needed more urgent scans.

**Target1:** Kenji breathed easier.

**Target2:** Kenji stayed anxious.

Review: 19w / 19w; 3w / 3w. Cleared sprain vs urgent scans with When framing.

### EA09h (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `maya_smoke_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`ea_res_smoke` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya feared the kitchen alarm meant a fire. When she checked the kitchen, she found only burnt toast.

**Context2:** Maya feared the kitchen alarm meant a fire. When she checked the kitchen, she saw thicker smoke rising.

**Target1:** Maya calmed down.

**Target2:** Maya stayed frightened.

Review: 18w / 18w; 3w / 3w. Harmless burnt toast vs thicker smoke with When framing.

### EA09i (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ravi_wallet_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09a` | parent=`EA09a`)

**Context1:** Ravi worried his wallet was stolen. Minutes later, a clerk returned it intact.

**Context2:** Ravi worried his wallet was stolen. Minutes later, a clerk reported finding nothing.

**Target1:** Ravi felt reassured.

**Target2:** Ravi remained uneasy.

Review: 13w / 13w; 3w / 3w. Matched target-synonym control replacing relieved/anxious.

### EA09j (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `zara_hail_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09b` | parent=`EA09b`)

**Context1:** Zara worried hail would crush her garden. Soon the clouds drifted away harmlessly.

**Context2:** Zara worried hail would crush her garden. Soon the clouds dropped heavy hail.

**Target1:** Zara breathed easier.

**Target2:** Zara remained uneasy.

Review: 13w / 13w; 3w / 3w. Matched synonym-predicate control replacing feared with worried.

### EA09k (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `ben_dog_home_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`ea_res_dog` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09c` | parent=`EA09c`)

**Context1:** Ben feared his dog had slipped out. When he checked the porch, he spotted it sleeping there.

**Context2:** Ben feared his dog had slipped out. When he checked the porch, he saw an empty yard.

**Target1:** Ben felt reassured.

**Target2:** Ben stayed worried.

Review: 17w / 17w; 3w / 3w. Matched past-tense control of EA09c updating both contexts and targets.

### EA09l (skill=`threat_fear_and_relief` | sub=`averted_threat_relief_varied_resolution` | `priya_phone_resolution` | design=`outcome_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/17, T:4/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`street_transit` | regularity_id=`ea_res_phone` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA09d` | parent=`EA09d`)

**Context1:** Priya worried her blue train ticket was gone. When she checked her coat pocket, she pulled it out.

**Context2:** Priya worried her blue train ticket was gone. When she checked her coat pocket, it was empty.

**Target1:** Priya relaxed at last.

**Target2:** Priya remained tense.

Review: 18w / 17w; 4w / 3w. Matched irrelevant-change control adding blue ticket detail.

### EA10a (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08a`)

**Context1:** When the dog trotted home safely, Maya felt relieved, while Leo stayed unfazed.

**Context2:** When the dog trotted home safely, Leo felt relieved, while Maya stayed unfazed.

**Target1:** Maya had worried about the dog.

**Target2:** Leo had worried about the dog.

Review: 13w / 13w; 6w / 6w. Reverse dog relief concern swap with When opener; matches EA08a and parent for EA10i.

### EA10b (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08b`)

**Context1:** The train waited at the platform. Nora breathed easier, whereas Sam stayed unbothered.

**Context2:** The train waited at the platform. Sam breathed easier, whereas Nora stayed unbothered.

**Target1:** Nora had feared missing the train.

**Target2:** Sam had feared missing the train.

Review: 13w / 13w; 6w / 6w. Reverse train relief concern swap; matches EA08b and parent for EA10j.

### EA10c (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_kate_badge_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`binding_control` | setting=`workplace` | regularity_id=`ea_relief_badge` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | cross_direction_pair_id=`EA08c`)

**Context1:** After a clerk returned the badge, Kate remained unfazed, while Ravi felt reassured.

**Context2:** After a clerk returned the badge, Ravi remained unfazed, while Kate felt reassured.

**Target1:** Ravi had been uneasy about the badge.

**Target2:** Kate had been uneasy about the badge.

Review: 13w / 13w; 7w / 7w. Reverse badge relief concern swap with After opener; matches EA08c.

### EA10d (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA09a`)

**Context1:** Once a clerk returned the wallet intact, Ravi breathed easier.

**Context2:** Once a clerk returned the wallet intact, Ravi stayed unmoved.

**Target1:** Ravi had feared the wallet was stolen.

**Target2:** Ravi had assumed the wallet was safe.

Review: 10w / 10w; 7w / 7w. Reverse single-agent wallet concern diagnosis with Once opener matching EA09a; parent for EA10k.

### EA10e (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `zara_hail_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:8/8 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`EA09b`)

**Context1:** After the storm clouds drifted away harmlessly, Zara relaxed at last.

**Context2:** After the storm clouds drifted away harmlessly, Zara stayed unbothered.

**Target1:** Zara had dreaded hail damage to her garden.

**Target2:** Zara had felt sure her garden was safe.

Review: 11w / 10w; 8w / 8w. Reverse single-agent storm concern diagnosis with After opener matching EA09b; parent for EA10l.

### EA10f (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `clara_ben_exam_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`binding_control` | setting=`school_study` | regularity_id=`ea_relief_exam` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Once the high exam grades came out, Ben remained unfazed, but Clara felt relieved.

**Context2:** Once the high exam grades came out, Clara remained unfazed, but Ben felt relieved.

**Target1:** Clara was nervous before the grades arrived.

**Target2:** Ben was nervous before the grades arrived.

Review: 14w / 14w; 7w / 7w. Two-agent reverse exam concern swap with Once opener.

### EA10g (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `hana_omar_tray_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`ea_relief_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** A server found the missing wallet under a booth. Hana calmed down, but Omar stayed unfazed.

**Context2:** A server found the missing wallet under a booth. Omar calmed down, but Hana stayed unfazed.

**Target1:** Hana had worried the wallet was lost.

**Target2:** Omar had worried the wallet was lost.

Review: 16w / 16w; 7w / 7w. Two-agent reverse wallet concern swap with opening safe outcome.

### EA10h (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `mia_jude_bike_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`ea_relief_bike` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** When the mechanic cleared the bike frame, Jude stayed unmoved, whereas Mia exhaled in relief.

**Context2:** When the mechanic cleared the bike frame, Mia stayed unmoved, whereas Jude exhaled in relief.

**Target1:** Mia was tense before the inspection finished.

**Target2:** Jude was tense before the inspection finished.

Review: 15w / 15w; 7w / 7w. Two-agent reverse bike concern swap with When opener.

### EA10i (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `maya_leo_dog_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`ea_relief_dog` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA10a` | parent=`EA10a`)

**Context1:** When the dog trotted home safely, Leo stayed unfazed, while Maya felt relieved.

**Context2:** When the dog trotted home safely, Maya stayed unfazed, while Leo felt relieved.

**Target1:** Maya had worried about the dog.

**Target2:** Leo had worried about the dog.

Review: 13w / 13w; 6w / 6w. Matched mention-order control of EA10a preserving exact word bags.

### EA10j (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `nora_sam_train_reverse` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | regularity_id=`ea_relief_train` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`2` | valence_alignment=`neutral` | matched=`EA10b` | parent=`EA10b`)

**Context1:** The train waited at the platform. Nora breathed easier, whereas Sam stayed unbothered.

**Context2:** The train waited at the platform. Sam breathed easier, whereas Nora stayed unbothered.

**Target1:** Nora had dreaded missing the train.

**Target2:** Sam had dreaded missing the train.

Review: 13w / 13w; 6w / 6w. Matched target-synonym control replacing feared with dreaded.

### EA10k (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `ravi_wallet_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workplace` | regularity_id=`ea_res_wallet` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA10d` | parent=`EA10d`)

**Context1:** Once a clerk returned the wallet intact, Ravi felt relieved.

**Context2:** Once a clerk returned the wallet intact, Ravi stayed unmoved.

**Target1:** Ravi had feared the wallet was stolen.

**Target2:** Ravi had assumed the wallet was safe.

Review: 10w / 10w; 7w / 7w. Matched synonym-predicate control replacing breathed easier with felt relieved.

### EA10l (skill=`threat_fear_and_relief` | sub=`reverse_prior_concern_from_relief` | `zara_hail_reverse` | design=`emotion_swap__concern_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:8/8 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_res_hail` | queried_property=`prior_concern` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`EA10e` | parent=`EA10e`)

**Context1:** After the dark storm clouds drifted away harmlessly, Zara relaxed at last.

**Context2:** After the dark storm clouds drifted away harmlessly, Zara stayed unbothered.

**Target1:** Zara had dreaded hail damage to her garden.

**Target2:** Zara had felt sure her garden was safe.

Review: 12w / 11w; 8w / 8w. Matched irrelevant-change control adding dark cloud detail.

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

### EA12a (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`aligned` | grid=`EA12` | row_factor=`aligned` | column_factor=`correct_first` | matched=`EA12b`)

**Context1:** Maya owned the dog and feared it was lost; Leo knew the dog was safe. Soon it trotted home.

**Context2:** Leo owned the dog and feared it was lost; Maya knew the dog was safe. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 aligned cell, worried owner first; parent for EA12c.

### EA12b (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | grid=`EA12` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`EA12a`)

**Context1:** Maya feared the dog was lost; Leo owned the dog but knew it was safe. Soon it trotted home.

**Context2:** Leo feared the dog was lost; Maya owned the dog but knew it was safe. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner first; parent for EA12d.

### EA12c (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`aligned` | grid=`EA12` | row_factor=`aligned` | column_factor=`correct_second` | matched=`EA12a` | parent=`EA12a`)

**Context1:** Leo knew the dog was safe; Maya owned the dog and feared it was lost. Soon it trotted home.

**Context2:** Maya knew the dog was safe; Leo owned the dog and feared it was lost. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 aligned cell, worried owner second, exact word multiset.

### EA12d (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `maya_leo_owner_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | grid=`EA12` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`EA12b` | parent=`EA12b`)

**Context1:** Leo owned the dog but knew it was safe; Maya feared the dog was lost. Soon it trotted home.

**Context2:** Maya owned the dog but knew it was safe; Leo feared the dog was lost. Soon it trotted home.

**Target1:** Maya felt relieved.

**Target2:** Leo felt relieved.

Review: 19w / 19w; 3w / 3w. Grid EA12 conflicting cell, worried non-owner second, exact word multiset.

### EA12e (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** The missing bike turned up nearby. Earlier, Nora worried it was stolen, while its owner Ben stayed calm.

**Context2:** The missing bike turned up nearby. Earlier, Ben worried it was stolen, while its owner Nora stayed calm.

**Target1:** Nora breathed easier.

**Target2:** Ben breathed easier.

Review: 18w / 18w; 3w / 3w. Opening safe outcome for worried non-owner vs calm bike owner; parent for EA12k.

### EA12f (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Jude owned the laptop and stayed unbothered, though Ravi feared it was ruined. Once it booted up, work resumed.

**Context2:** Ravi owned the laptop and stayed unbothered, though Jude feared it was ruined. Once it booted up, work resumed.

**Target1:** Ravi felt reassured.

**Target2:** Jude felt reassured.

Review: 19w / 19w; 3w / 3w. Worried non-owner vs unbothered laptop owner with Once closer; parent for EA12l.

### EA12g (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `hana_ali_car_hail` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Ali owned the car and stayed unbothered, while Hana dreaded hail denting it. The hail left no dents.

**Context2:** Hana owned the car and stayed unbothered, while Ali dreaded hail denting it. The hail left no dents.

**Target1:** Hana relaxed at last.

**Target2:** Ali relaxed at last.

Review: 18w / 18w; 4w / 4w. Worried non-owner and calm car owner learn the car was undamaged.

### EA12h (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `rosa_owen_train_ticket` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Rosa feared the ticket was invalid; Owen held it and stayed calm. When the scanner accepted it, boarding began.

**Context2:** Owen feared the ticket was invalid; Rosa held it and stayed calm. When the scanner accepted it, boarding began.

**Target1:** Rosa felt relieved.

**Target2:** Owen felt relieved.

Review: 19w / 19w; 3w / 3w. Anxious companion vs calm ticket holder with When closer.

### EA12i (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `mia_sam_glass_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** A server caught the slipping camera in time. Its owner Sam stayed calm, while Mia had been alarmed.

**Context2:** A server caught the slipping camera in time. Its owner Mia stayed calm, while Sam had been alarmed.

**Target1:** Mia exhaled in relief.

**Target2:** Sam exhaled in relief.

Review: 18w / 18w; 4w / 4w. Opening safe outcome for alarmed friend vs calm camera owner.

### EA12j (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `zara_clara_passport_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting`)

**Context1:** Zara feared the passport was lost; its owner Clara knew where it was. Soon the owner brought it out.

**Context2:** Clara feared the passport was lost; its owner Zara knew where it was. Soon the owner brought it out.

**Target1:** Zara calmed down.

**Target2:** Clara calmed down.

Review: 19w / 19w; 3w / 3w. Worried friend vs informed passport owner.

### EA12k (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `nora_ben_bike_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:3/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`sport_recreation` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | matched=`EA12e` | parent=`EA12e`)

**Context1:** The missing bike turned up nearby. Earlier, Nora worried it was stolen, while its owner Ben stayed calm.

**Context2:** The missing bike turned up nearby. Earlier, Ben worried it was stolen, while its owner Nora stayed calm.

**Target1:** Nora felt relieved.

**Target2:** Ben felt relieved.

Review: 18w / 18w; 3w / 3w. Matched target-synonym control replacing breathed easier with felt relieved.

### EA12l (skill=`emotion_cue_dissociation` | sub=`ownership_or_stake_vs_prior_worry` | `ravi_jude_laptop_owner` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`workplace` | regularity_id=`ea_owner_vs_worry` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`threat_appraisal` | agent_count=`2` | valence_alignment=`conflicting` | matched=`EA12f` | parent=`EA12f`)

**Context1:** Jude owned the grey laptop and stayed unbothered, though Ravi feared it was ruined. Once it booted up, work resumed.

**Context2:** Ravi owned the grey laptop and stayed unbothered, though Jude feared it was ruined. Once it booted up, work resumed.

**Target1:** Ravi felt reassured.

**Target2:** Jude felt reassured.

Review: 20w / 20w; 3w / 3w. Matched irrelevant-change control adding grey laptop detail.

### EA13a (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Hana assumed her tart would burn. When she opens the oven, it comes out golden.

**Context2:** Hana assumed her tart would brown nicely. When she opens the oven, it comes out golden.

**Target1:** Hana is amazed.

**Target2:** Hana is unfazed.

Review: 15w / 16w; 3w / 3w. Golden tart surprises pessimist vs expected outcome with symmetric When framing; parent for EA13i.

### EA13b (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Ali counted on a championship win. When the final buzzer sounds, his team has suffered a loss.

**Context2:** Ali counted on a championship win. When the final buzzer sounds, his team has won easily.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 17w / 16w; 3w / 3w. Unexpected loss stuns vs expected championship win with When framing; parent for EA13j.

### EA13c (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Omar opens his paycheck and finds a small gift card. Earlier, he predicted just his regular pay.

**Context2:** Omar opens his paycheck and finds a big holiday bonus. Earlier, he predicted a big holiday bonus.

**Target1:** Omar is surprised.

**Target2:** Omar is unsurprised.

Review: 17w / 17w; 3w / 3w. Opening direct observation for unexpected small gift card vs expected big holiday bonus; parent for EA13k.

### EA13d (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Maya figured on clear skies today. When she steps outside, cold hail batters her porch.

**Context2:** Maya figured on clear skies today. When she steps outside, bright sun warms her porch.

**Target1:** Maya looks startled.

**Target2:** Maya looks composed.

Review: 15w / 15w; 3w / 3w. Unexpected hail startles vs expected bright sun with When framing; parent for EA13l.

### EA13e (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `sam_top_score_vs_pass` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Expecting to fail the tough quiz, Sam earns a modest passing grade.

**Context2:** Expecting to ace the tough quiz, Sam earns a perfect top grade.

**Target1:** Sam is astonished.

**Target2:** Sam is unfazed.

Review: 12w / 12w; 3w / 3w. Unexpected modest pass astonishes vs expected top grade.

### EA13f (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `nora_bus_early_vs_delay` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Nora expected a long bus delay. When she reaches the stop, the bus pulls up early.

**Context2:** Nora expected the bus to arrive early. When she reaches the stop, the bus pulls up early.

**Target1:** Nora feels surprised.

**Target2:** Nora feels unsurprised.

Review: 16w / 17w; 3w / 3w. Early bus surprises pessimist vs expected early arrival with When framing.

### EA13g (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `eli_closed_vs_open` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Eli sees the cafe's neon Open sign glowing. Earlier, he was sure the cafe had closed early.

**Context2:** Eli sees the cafe's neon Open sign glowing. Earlier, he was sure the cafe would stay open.

**Target1:** Eli looks taken aback.

**Target2:** Eli looks unsurprised.

Review: 17w / 17w; 4w / 3w. Opening direct observation for unexpected open cafe vs expected open cafe.

### EA13h (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ben_empty_vs_prize` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:18/19, T:3/3 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting`)

**Context1:** Ben figured the box was completely empty. When he lifts the lid, he finds a spare pen inside.

**Context2:** Ben figured the box held a big trophy. When he lifts the lid, he finds a big trophy inside.

**Target1:** Ben is surprised.

**Target2:** Ben is unsurprised.

Review: 18w / 19w; 3w / 3w. Unexpected spare pen surprises vs expected trophy with When framing.

### EA13i (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `hana_tart_burn_vs_gold` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:3/3 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13a` | parent=`EA13a`)

**Context1:** Hana assumed her tart would burn. When she opened the oven, it came out golden.

**Context2:** Hana assumed her tart would brown nicely. When she opened the oven, it came out golden.

**Target1:** Hana was amazed.

**Target2:** Hana was unfazed.

Review: 15w / 16w; 3w / 3w. Matched past-tense control of EA13a updating both contexts and targets.

### EA13j (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `ali_win_vs_upset` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:3/3 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sport_recreation` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13b` | parent=`EA13b`)

**Context1:** Ali expected a championship win. When the final buzzer sounds, his team has suffered a loss.

**Context2:** Ali expected a championship win. When the final buzzer sounds, his team has won easily.

**Target1:** Ali looks stunned.

**Target2:** Ali looks unsurprised.

Review: 16w / 15w; 3w / 3w. Matched synonym-predicate control replacing counted on with expected.

### EA13k (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `omar_bonus_vs_gift` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/3 | control=`target_synonym` | target_synonym=`synonym` | setting=`workplace` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13c` | parent=`EA13c`)

**Context1:** Omar opens his paycheck and finds a small gift card. Earlier, he predicted just his regular pay.

**Context2:** Omar opens his paycheck and finds a big holiday bonus. Earlier, he predicted a big holiday bonus.

**Target1:** Omar looks taken aback.

**Target2:** Omar looks unfazed.

Review: 17w / 17w; 4w / 3w. Matched target-synonym control replacing surprised/unsurprised.

### EA13l (skill=`emotion_cue_dissociation` | sub=`desirability_vs_expectation_in_surprise` | `maya_storm_vs_sun` | design=`expectation_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:3/3 | control=`irrelevant_change` | irrelevant_change=`object_color` | setting=`outdoor_nature` | regularity_id=`ea_desire_vs_exp` | queried_property=`emotion` | inference_strength=`expected` | antecedent_type=`expectation` | agent_count=`1` | valence_alignment=`conflicting` | matched=`EA13d` | parent=`EA13d`)

**Context1:** Maya figured on clear skies today. When she steps outside, cold hail batters her blue porch.

**Context2:** Maya figured on clear skies today. When she steps outside, bright sun warms her blue porch.

**Target1:** Maya looks startled.

**Target2:** Maya looks composed.

Review: 16w / 16w; 3w / 3w. Matched irrelevant-change control adding blue porch detail.
