# Agent properties: needs_and_preferences

Compiled release `agent_properties_v0_1` containing **212 pairs** across **1 family**, **5 skills**, **25 sub-scenarios**, and **151 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `needs_and_preferences` | `bodily_states_to_desire` | 7 | 35 | 49 (35 + 14) | 20.00% |
| `needs_and_preferences` | `consumption_and_satiation` | 7 | 36 | 50 (36 + 14) | 20.00% |
| `needs_and_preferences` | `situational_desirability` | 4 | 31 | 41 (31 + 10) | 20.00% |
| `needs_and_preferences` | `personal_preferences` | 4 | 24 | 36 (24 + 12) | 20.00% |
| `needs_and_preferences` | `needs_cue_dissociation` | 3 | 25 | 36 (25 + 11) | 20.00% |

## Family: `needs_and_preferences` (151 scenes, 212 pairs)

### NP01a (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `table_soup_famished_vs_full` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07a`)

**Context1:** Owen feels famished at the table and sees warm soup.

**Context2:** Owen feels comfortably full at the table and sees warm soup.

**Target1:** Owen wants a bowl of soup.

**Target2:** Owen does not want any soup.

Review: 10w / 11w; 6w / 6w. Hunger vs fullness with warm soup; parent for NP01f and forward match for NP07a.

### NP01b (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `office_rolls_ravenous_vs_stuffed` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A plate of warm rolls arrives while Maya grows ravenous at her office desk.

**Context2:** A plate of warm rolls arrives while Maya stays completely stuffed at her office desk.

**Target1:** Maya would like a warm roll.

**Target2:** Maya would rather skip the rolls.

Review: 14w / 15w; 6w / 6w. Option-first office scene contrasting ravenous vs stuffed; parent for NP01g.

### NP01c (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `cafe_direct_hunger_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_hunger_direct_goal` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa has a rumbling, empty stomach before the noon break at the cafe.

**Context2:** Rosa has already had plenty to eat before the noon break at the cafe.

**Target1:** Rosa craves something to eat.

**Target2:** Rosa has no appetite for food.

Review: 13w / 14w; 5w / 6w. Direct hunger goal with location at end.

### NP01d (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `camp_famished_vs_chilled` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:5/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_hunger_cross_need` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude is famished. He sits beside the campfire.

**Context2:** Jude is badly chilled. He sits beside the campfire.

**Target1:** Jude craves a warm meal.

**Target2:** Jude hopes for a wool blanket.

Review: 8w / 9w; 5w / 6w. Cross-need specificity pairing hunger against cold with two positive targets.

### NP01e (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `study_bread_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`school_study` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Nora sits starving while Ben sits stuffed during the study break beside a loaf of bread.

**Context2:** Ben sits starving while Nora sits stuffed during the study break beside a loaf of bread.

**Target1:** Nora would like a slice of bread.

**Target2:** Ben would like a slice of bread.

Review: 16w / 16w; 7w / 7w. Exact word-bag binding control swapping starving vs stuffed agents.

### NP01f (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `table_soup_famished_vs_full` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP01a` | parent=`NP01a`)

**Context1:** At the table, Owen sees warm soup and feels famished.

**Context2:** At the table, Owen sees warm soup and feels comfortably full.

**Target1:** Owen wants a bowl of soup.

**Target2:** Owen does not want any soup.

Review: 10w / 11w; 6w / 6w. Matched clause-order control of NP01a preserving exact context word bags.

### NP01g (skill=`bodily_states_to_desire` | sub=`hunger_and_fullness_to_desire` | `office_rolls_ravenous_vs_stuffed` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`np_hunger_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP01b` | parent=`NP01b`)

**Context1:** A plate of warm rolls arrived while Maya grew ravenous at her office desk.

**Context2:** A plate of warm rolls arrived while Maya stayed completely stuffed at her office desk.

**Target1:** Maya wanted a warm roll.

**Target2:** Maya skipped the warm rolls.

Review: 14w / 15w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP02a (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `fountain_parched_vs_hydrated` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/8 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07b`)

**Context1:** Ravi feels parched beside a water fountain after practice.

**Context2:** Ravi feels hydrated beside a water fountain after practice.

**Target1:** Ravi wants a drink of water.

**Target2:** Ravi does not want a drink of water.

Review: 9w / 9w; 6w / 8w. Parched vs hydrated beside plain water fountain; parent for NP02f and forward match for NP07b.

### NP02b (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `camp_canteen_dry_throat` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:7/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A cool canteen of plain water sits nearby while Nora has a dry throat at camp.

**Context2:** A cool canteen of plain water sits nearby while Nora feels well hydrated at camp.

**Target1:** Nora would like a sip of water.

**Target2:** Nora does not want any water.

Review: 16w / 15w; 7w / 6w. Option-first outdoor canteen scene; parent for NP02g.

### NP02c (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `station_direct_thirst_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_thirst_direct_goal` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali is thirsty. He waits on the platform for the tram.

**Context2:** Ali is hydrated. He waits on the platform for the tram.

**Target1:** Ali craves something cool to drink.

**Target2:** Ali does not need a drink.

Review: 11w / 11w; 6w / 6w. Two-sentence direct thirst goal on station platform.

### NP02d (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `court_parched_vs_exhausted` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_thirst_cross_need` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen feels parched with a dry throat. He just walked off the tennis court.

**Context2:** Owen feels exhausted with heavy eyelids. He just walked off the tennis court.

**Target1:** Owen craves a glass of cold water.

**Target2:** Owen needs to lie down and rest.

Review: 14w / 13w; 7w / 7w. Cross-need specificity pairing thirst against fatigue with positive targets.

### NP02e (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `office_pitcher_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:8/8 | tier=`binding_control` | setting=`workplace` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kate is thirsty and Leo is hydrated while a pitcher of water sits in the office.

**Context2:** Leo is thirsty and Kate is hydrated while a pitcher of water sits in the office.

**Target1:** Kate would like a glass of water now.

**Target2:** Leo would like a glass of water now.

Review: 16w / 16w; 8w / 8w. Exact word-bag binding control swapping thirsty vs hydrated office workers.

### NP02f (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `fountain_parched_vs_hydrated` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP02a` | parent=`NP02a`)

**Context1:** Ravi feels parched beside a water fountain after practice.

**Context2:** Ravi feels hydrated beside a water fountain after practice.

**Target1:** Ravi would like a drink of water.

**Target2:** Ravi would rather skip the water.

Review: 9w / 9w; 7w / 6w. Matched target paraphrase of NP02a about wanting water.

### NP02g (skill=`bodily_states_to_desire` | sub=`thirst_and_hydration_to_desire` | `camp_canteen_dry_throat` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/15, T:7/6 | control=`irrelevant_change` | irrelevant_change=`blue_pack` | setting=`outdoor_nature` | regularity_id=`np_thirst_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP02b` | parent=`NP02b`)

**Context1:** A cool canteen sits beside a blue pack while Nora has a dry throat at camp.

**Context2:** A cool canteen sits beside a blue pack while Nora feels well hydrated at camp.

**Target1:** Nora would like a sip of water.

**Target2:** Nora does not want any water.

Review: 16w / 15w; 7w / 6w. Matched irrelevant-change control adding a blue pack.

### NP03a (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `dorm_bed_exhausted_vs_awake` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli feels exhausted as he glances over at his soft bed in the dorm room.

**Context2:** Eli feels wide awake as he glances over at his soft bed in the dorm room.

**Target1:** Eli wants to take a nap.

**Target2:** Eli does not want to sleep.

Review: 15w / 16w; 6w / 6w. Exhausted vs wide awake glancing at dorm bed; parent for NP03f.

### NP03b (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `station_bench_worn_out` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** An empty bench sits nearby while Kate grows worn out at the station.

**Context2:** An empty bench sits nearby while Kate stays energetic at the station.

**Target1:** Kate would like to sit and rest.

**Target2:** Kate prefers to keep moving.

Review: 13w / 12w; 7w / 5w. Option-first station bench contrast; parent for NP03g.

### NP03c (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `home_direct_rest_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_fatigue_direct_goal` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara is completely drained with heavy eyelids in the living room.

**Context2:** Zara is completely refreshed and wide awake in the living room.

**Target1:** Zara needs to go to bed soon.

**Target2:** Zara hopes to stay up longer.

Review: 11w / 11w; 7w / 6w. Direct sleep/rest goal in living room.

### NP03d (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `office_exhausted_vs_ravenous` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_fatigue_cross_need` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji feels exhausted. He finishes his late shift at the office.

**Context2:** Kenji feels ravenous. He finishes his late shift at the office.

**Target1:** Kenji would like to get some sleep.

**Target2:** Kenji would like to grab some dinner.

Review: 11w / 11w; 7w / 7w. Cross-need specificity pairing exhaustion against hunger.

### NP03e (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `cafe_couch_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Priya sits drained while Clara sits alert beside a quiet booth at the cafe.

**Context2:** Clara sits drained while Priya sits alert beside a quiet booth at the cafe.

**Target1:** Priya needs a quiet rest now.

**Target2:** Clara needs a quiet rest now.

Review: 14w / 14w; 6w / 6w. Exact word-bag binding control swapping drained vs alert agents.

### NP03f (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `dorm_bed_exhausted_vs_awake` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP03a` | parent=`NP03a`)

**Context1:** As he glances over at his soft bed in the dorm room, Eli feels exhausted.

**Context2:** As he glances over at his soft bed in the dorm room, Eli feels wide awake.

**Target1:** Eli wants to take a nap.

**Target2:** Eli does not want to sleep.

Review: 15w / 16w; 6w / 6w. Matched clause-order control of NP03a preserving exact context word bags.

### NP03g (skill=`bodily_states_to_desire` | sub=`fatigue_and_rest_to_desire` | `station_bench_worn_out` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/5 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`np_fatigue_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP03b` | parent=`NP03b`)

**Context1:** An empty bench sat nearby while Kate grew worn out at the station.

**Context2:** An empty bench sat nearby while Kate stayed energetic at the station.

**Target1:** Kate wanted to sit and rest.

**Target2:** Kate preferred to keep moving.

Review: 13w / 12w; 6w / 5w. Matched past-tense control updating both contexts and targets.

### NP04a (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `tram_direct_thermal_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_thermal_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07c`)

**Context1:** Omar is freezing with stiff fingers. He waits outside for the tram.

**Context2:** Omar is sweltering with sweaty palms. He waits outside for the tram.

**Target1:** Omar wants to warm up.

**Target2:** Omar wants to cool down.

Review: 12w / 12w; 5w / 5w. Direct thermal regulatory goal; parent for NP04f and forward match for NP07c.

### NP04b (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `cafe_hot_vs_iced_drink` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_thermal_drink` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo feels chilled to the bone while reading the drink menu at the cafe counter.

**Context2:** Leo feels overheated and sweaty while reading the drink menu at the cafe counter.

**Target1:** Leo would like a hot drink.

**Target2:** Leo would like an iced drink.

Review: 15w / 14w; 6w / 6w. Hot vs iced drink at cafe counter; parent for NP04g.

### NP04c (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `park_sun_vs_shade` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_thermal_location` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Zara is shivering cold on the park bench while glancing toward the sunny lawn.

**Context2:** Zara is sweltering hot on the park bench while glancing toward the sunny lawn.

**Target1:** Zara wants to sit in the sun.

**Target2:** Zara wants to sit in the shade.

Review: 14w / 14w; 7w / 7w. Sun vs shade preference on park bench.

### NP04d (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `hallway_sweater_vs_shirt` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_thermal_clothing` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara turns chilly and shivering before heading out the door in the hallway.

**Context2:** Clara turns flushed and overheated before heading out the door in the hallway.

**Target1:** Clara wants a thick wool sweater.

**Target2:** Clara wants a light cotton shirt.

Review: 13w / 13w; 6w / 6w. Clothing layer choice in hallway.

### NP04e (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `office_heater_vs_fan` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_thermal_climate` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina feels cold and shivers while working on reports at her office desk.

**Context2:** Amina feels hot and sweats while working on reports at her office desk.

**Target1:** Amina hopes for the heater on.

**Target2:** Amina hopes for the fan on.

Review: 13w / 13w; 6w / 6w. Indoor heater vs fan with location at end.

### NP04f (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `tram_direct_thermal_goal` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_thermal_to_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP04a` | parent=`NP04a`)

**Context1:** Omar is freezing with stiff fingers. He waits outside for the tram.

**Context2:** Omar is sweltering with sweaty palms. He waits outside for the tram.

**Target1:** Omar craves some warmth right now.

**Target2:** Omar craves cooler air right now.

Review: 12w / 12w; 6w / 6w. Matched target-synonym control of NP04a.

### NP04g (skill=`bodily_states_to_desire` | sub=`thermal_discomfort_to_desire` | `cafe_hot_vs_iced_drink` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | control=`irrelevant_change` | irrelevant_change=`wooden_stool` | setting=`shop_cafe` | regularity_id=`np_thermal_drink` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP04b` | parent=`NP04b`)

**Context1:** Leo feels chilled to the bone beside a wooden stool reading the drink menu.

**Context2:** Leo feels overheated and sweaty beside a wooden stool reading the drink menu.

**Target1:** Leo would like a hot drink.

**Target2:** Leo would like an iced drink.

Review: 14w / 13w; 6w / 6w. Matched irrelevant-change control adding a wooden stool.

### NP05a (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `office_ankle_vs_wrist` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_pain_limb_specificity` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam has a sore ankle as he plans to move boxes at work.

**Context2:** Sam has a sore wrist as he plans to move boxes at work.

**Target1:** Sam prefers to avoid climbing the stairs.

**Target2:** Sam prefers to avoid lifting heavy boxes.

Review: 13w / 13w; 7w / 7w. One-word body-part swap testing ankle vs wrist pain specificity; parent for NP05f.

### NP05b (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `home_headache_lights` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_pain_headache_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07d`)

**Context1:** Bright ceiling lights hum while Ben suffers a pounding headache at home.

**Context2:** Bright ceiling lights hum while Ben feels completely fine at home.

**Target1:** Ben needs a quiet, dim room.

**Target2:** Ben is fine keeping the lights on.

Review: 12w / 11w; 6w / 7w. Option-first headache light-sensitivity scene; parent for NP05g and forward match for NP07d.

### NP05c (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `field_swollen_ankle_ice` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_pain_targeted_relief` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana's ankle is swollen beside an ice pack after the game.

**Context2:** Hana's ankle is fine beside an ice pack after the game.

**Target1:** Hana hopes for the ice pack.

**Target2:** Hana does not need the ice pack.

Review: 11w / 11w; 6w / 7w. Targeted ice-pack relief for swollen ankle.

### NP05d (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `choir_raw_throat` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_pain_throat_avoid` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia has a raw throat just as loud choir practice begins in school.

**Context2:** Mia has a clear throat just as loud choir practice begins in school.

**Target1:** Mia would rather rest her voice.

**Target2:** Mia is fine singing along.

Review: 13w / 13w; 6w / 5w. Raw throat avoiding vocal strain in choir.

### NP05e (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `picnic_sunburn_lotion` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_pain_skin_relief` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A bottle of soothing lotion sits nearby while Jude feels stinging sunburn outdoors.

**Context2:** A bottle of soothing lotion sits nearby while Jude feels healthy skin outdoors.

**Target1:** Jude craves the soothing lotion.

**Target2:** Jude does not want any lotion.

Review: 13w / 13w; 5w / 6w. Option-first skin burn relief scene.

### NP05f (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `office_ankle_vs_wrist` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`np_pain_limb_specificity` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP05a` | parent=`NP05a`)

**Context1:** Sam had a sore ankle as he planned to move boxes at work.

**Context2:** Sam had a sore wrist as he planned to move boxes at work.

**Target1:** Sam preferred to avoid climbing the stairs.

**Target2:** Sam preferred to avoid lifting heavy boxes.

Review: 13w / 13w; 7w / 7w. Matched past-tense control updating both contexts and targets.

### NP05g (skill=`bodily_states_to_desire` | sub=`physical_pain_to_desire` | `home_headache_lights` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/7 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_pain_headache_desire` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP05b` | parent=`NP05b`)

**Context1:** While Ben suffers a pounding headache at home, bright ceiling lights hum.

**Context2:** While Ben feels completely fine at home, bright ceiling lights hum.

**Target1:** Ben needs a quiet, dim room.

**Target2:** Ben is fine keeping the lights on.

Review: 12w / 11w; 6w / 7w. Matched clause-order control of NP05b preserving exact context word bags.

### NP06a (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `bus_carsick_fresh_air` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_nausea_fresh_air` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Maya feels queasy and carsick while riding in the back seat of the bus.

**Context2:** Maya feels completely steady and well while riding in the back seat of the bus.

**Target1:** Maya needs to step off for air.

**Target2:** Maya is fine staying on the bus.

Review: 14w / 15w; 7w / 7w. Bus carsickness vs steady feeling; parent for NP06f.

### NP06b (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `cafe_nauseous_vs_famished` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_nausea_vs_hunger` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP07e`)

**Context1:** A plate of warm garlic pasta waits at the cafe while Ben grows deeply nauseous.

**Context2:** A plate of warm garlic pasta waits at the cafe while Ben grows deeply famished.

**Target1:** Ben wants to get fresh air.

**Target2:** Ben would like to eat pasta.

Review: 15w / 15w; 6w / 6w. Cross-need nausea vs hunger contrast; forward match for NP07e.

### NP06c (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `track_winded_catch_breath` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_breathless_pause` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo is badly winded at the edge of the track.

**Context2:** Leo is breathing calmly at the edge of the track.

**Target1:** Leo needs to pause and breathe.

**Target2:** Leo is ready to keep running.

Review: 10w / 10w; 6w / 6w. Winded breathlessness vs calm breathing; parent for NP06g.

### NP06d (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `fire_smoke_stinging_eyes` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/7 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_surface_irritation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara's eyes sting and water sharply while she sits near the garden fire.

**Context2:** Clara's eyes feel completely comfortable while she sits near the garden fire.

**Target1:** Clara wants to move away from smoke.

**Target2:** Clara is fine sitting by the fire.

Review: 13w / 12w; 7w / 7w. Smoke-stung eyes vs comfortable eyes near garden fire.

### NP06e (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `sweater_scratchy_collar` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_surface_irritation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ali's neck itches sharply under the rough collar of his sweater indoors.

**Context2:** Ali's neck feels completely smooth under the soft collar of his sweater indoors.

**Target1:** Ali wishes to remove the sweater.

**Target2:** Ali is comfortable wearing the sweater.

Review: 12w / 13w; 6w / 6w. Itchy fabric irritation vs comfortable collar.

### NP06f (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `bus_carsick_fresh_air` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_nausea_fresh_air` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP06a` | parent=`NP06a`)

**Context1:** Maya feels queasy and carsick while riding in the back seat of the bus.

**Context2:** Maya feels completely steady and well while riding in the back seat of the bus.

**Target1:** Maya craves cool outdoor air.

**Target2:** Maya stays comfortable riding along.

Review: 14w / 15w; 5w / 5w. Matched target-synonym control of NP06a.

### NP06g (skill=`bodily_states_to_desire` | sub=`nausea_breathlessness_and_irritation` | `track_winded_catch_breath` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`irrelevant_change` | irrelevant_change=`green_shoes` | setting=`sport_recreation` | regularity_id=`np_breathless_pause` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP06c` | parent=`NP06c`)

**Context1:** Wearing green shoes, Leo is badly winded at the track.

**Context2:** Wearing green shoes, Leo is breathing calmly at the track.

**Target1:** Leo needs to pause and breathe.

**Target2:** Leo is ready to keep running.

Review: 10w / 10w; 6w / 6w. Matched irrelevant-change control adding green shoes.

### NP07a (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `plain_rice_hunger_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP01a`)

**Context1:** Clara eagerly wants a second helping of plain boiled rice at dinner.

**Context2:** Clara refuses any more of the plain boiled rice at dinner.

**Target1:** Clara still feels hungry.

**Target2:** Clara already feels full.

Review: 12w / 11w; 4w / 4w. Reverse hunger diagnosis via plain rice; parent for NP07f and cross-direction match for NP01a.

### NP07b (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `plain_water_thirst_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`np_thirst_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP02a`)

**Context1:** Zara craves another tall glass of plain tap water after the lecture.

**Context2:** Zara turns down another glass of plain tap water after the lecture.

**Target1:** Zara feels thirsty right now.

**Target2:** Zara feels well hydrated now.

Review: 12w / 12w; 5w / 5w. Reverse thirst diagnosis via plain water; cross-direction match for NP02a.

### NP07c (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `coat_vs_shade_thermal_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:8/8, T:3/3 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`np_thermal_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP04a`)

**Context1:** Ben strongly wants a wool coat after practice.

**Context2:** Ben strongly wants an icy drink after practice.

**Target1:** Ben feels chilled.

**Target2:** Ben feels overheated.

Review: 8w / 8w; 3w / 3w. Reverse thermal diagnosis; parent for NP07g and cross-direction match for NP04a.

### NP07d (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `lights_vs_heel_pain_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:4/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_pain_headache_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP05b`)

**Context1:** Sam asks to dim the bright lights at work.

**Context2:** Sam asks to skip the steep stairs at work.

**Target1:** Sam has a headache.

**Target2:** Sam has a sore foot.

Review: 9w / 9w; 4w / 5w. Reverse localized pain diagnosis without leaking foot in context; cross-direction match for NP05b.

### NP07e (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `air_vs_stew_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_nausea_vs_hunger` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP06b`)

**Context1:** Maya pushes the bowl of warm stew aside and asks for fresh air.

**Context2:** Maya pulls the bowl of warm stew closer and asks for a spoon.

**Target1:** Maya feels nauseous right now.

**Target2:** Maya feels famished right now.

Review: 13w / 13w; 5w / 5w. Reverse nausea vs hunger diagnosis; cross-direction match for NP06b.

### NP07f (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `plain_rice_hunger_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:4/4 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`np_hunger_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP07a` | parent=`NP07a`)

**Context1:** Clara eagerly wanted a second helping of plain boiled rice at dinner.

**Context2:** Clara refused any more of the plain boiled rice at dinner.

**Target1:** Clara still felt hungry.

**Target2:** Clara already felt full.

Review: 12w / 11w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP07g (skill=`bodily_states_to_desire` | sub=`reverse_bodily_desire_diagnosis` | `coat_vs_shade_thermal_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:8/8, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_thermal_to_desire` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP07c` | parent=`NP07c`)

**Context1:** Ben strongly wants a wool coat after practice.

**Context2:** Ben strongly wants an icy drink after practice.

**Target1:** Ben feels cold right now.

**Target2:** Ben feels overheated right now.

Review: 8w / 8w; 5w / 5w. Matched target-synonym control replacing chilled with cold.

### NP08a (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `home_meals_ate_vs_skipped` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:3/3 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14a`)

**Context1:** Maya ate a huge lunch and dinner at home today.

**Context2:** Maya skipped both lunch and dinner at home today.

**Target1:** Maya is full.

**Target2:** Maya is hungry.

Review: 10w / 9w; 3w / 3w. Tight minimal pair eating vs skipping meals; parent for NP08f and forward match for NP14a.

### NP08b (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `office_sandwiches_shift` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam finished two large sandwiches during his long office shift.

**Context2:** Sam missed every meal break during his long office shift.

**Target1:** Sam feels comfortably full.

**Target2:** Sam feels quite famished.

Review: 10w / 10w; 4w / 4w. Office meal consumption vs missed breaks; parent for NP08g.

### NP08c (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `cafe_pastry_breakfast` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa ate a hearty bowl of oats this morning at the cafe.

**Context2:** Rosa skipped her bowl of oats this morning at the cafe.

**Target1:** Rosa has a satisfied stomach.

**Target2:** Rosa has an empty stomach.

Review: 12w / 11w; 5w / 5w. Tight cafe oats vs skipped breakfast minimal pair.

### NP08d (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `school_lunch_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`binding_control` | setting=`school_study` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar ate two thick sandwiches during lunch while Priya worked right through lunch.

**Context2:** Priya ate two thick sandwiches during lunch while Omar worked right through lunch.

**Target1:** Omar is well fed.

**Target2:** Priya is well fed.

Review: 13w / 13w; 4w / 4w. Exact word-bag binding control swapping who ate vs skipped lunch.

### NP08e (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `transit_delay_snack` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kenji ate a big lunch during the long train ride.

**Context2:** Kenji skipped his lunch during the long train ride.

**Target1:** Kenji ends up comfortably satisfied.

**Target2:** Kenji ends up deeply hungry.

Review: 10w / 9w; 5w / 5w. Eating vs skipping lunch during a long train ride.

### NP08f (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `home_meals_ate_vs_skipped` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:3/3 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP08a` | parent=`NP08a`)

**Context1:** At home today, Maya ate a huge lunch and dinner.

**Context2:** At home today, Maya skipped both lunch and dinner.

**Target1:** Maya is full.

**Target2:** Maya is hungry.

Review: 10w / 9w; 3w / 3w. Matched clause-order control of NP08a preserving exact context word bags.

### NP08g (skill=`consumption_and_satiation` | sub=`eating_and_food_satiation` | `office_sandwiches_shift` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`tense` | tense=`past` | setting=`workplace` | regularity_id=`np_eat_to_fullness` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP08b` | parent=`NP08b`)

**Context1:** Sam had finished two large sandwiches during his long office shift.

**Context2:** Sam had missed every meal break during his long office shift.

**Target1:** Sam felt comfortably full.

**Target2:** Sam felt quite famished.

Review: 11w / 11w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP09a (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `race_bottle_vs_none` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:3/3 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14c`)

**Context1:** Leo drank a full bottle of water during the hot race.

**Context2:** Leo went without a drop of water during the hot race.

**Target1:** Leo feels hydrated.

**Target2:** Leo feels parched.

Review: 11w / 11w; 3w / 3w. Drinking vs skipping water during race; parent for NP09f and forward match for NP14c.

### NP09b (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `trail_hike_water_sips` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/4 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora hiked uphill under bright sun. She sipped cold water at every mile.

**Context2:** Nora hiked uphill under bright sun. She left her water bottle back at camp.

**Target1:** Nora is well hydrated.

**Target2:** Nora is deeply thirsty.

Review: 13w / 14w; 4w / 4w. Two-sentence outdoor hike hydration contrast; parent for NP09g.

### NP09c (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `exam_hall_water_cup` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara drank two tall glasses of water during the long exam.

**Context2:** Clara drank no water at all during the long exam.

**Target1:** Clara feels nicely refreshed.

**Target2:** Clara has a dry throat.

Review: 11w / 10w; 4w / 5w. Hydration during a long school exam.

### NP09d (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `garden_watering_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Jude drank cold lemonade after weeding the yard while Mia skipped drinks altogether.

**Context2:** Mia drank cold lemonade after weeding the yard while Jude skipped drinks altogether.

**Target1:** Jude stays hydrated and cool.

**Target2:** Mia stays hydrated and cool.

Review: 13w / 13w; 5w / 5w. Exact word-bag binding control swapping who drank vs skipped fluids.

### NP09e (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `office_water_cooler` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen sipped cool water throughout his afternoon office calls.

**Context2:** Owen skipped all water throughout his afternoon office calls.

**Target1:** Owen feels refreshed and hydrated.

**Target2:** Owen feels dry-mouthed and thirsty.

Review: 9w / 9w; 5w / 5w. Workplace afternoon water intake vs skipping.

### NP09f (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `race_bottle_vs_none` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP09a` | parent=`NP09a`)

**Context1:** Leo drank a full bottle of water during the hot race.

**Context2:** Leo went without a drop of water during the hot race.

**Target1:** Leo feels well quenched.

**Target2:** Leo feels very thirsty.

Review: 11w / 11w; 4w / 4w. Matched target-synonym control replacing hydrated / parched.

### NP09g (skill=`consumption_and_satiation` | sub=`drinking_and_thirst_satiation` | `trail_hike_water_sips` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | control=`irrelevant_change` | irrelevant_change=`red_hat` | setting=`outdoor_nature` | regularity_id=`np_drink_to_hydration` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP09b` | parent=`NP09b`)

**Context1:** Wearing a red hat, Nora hiked uphill under bright sun and sipped cold water.

**Context2:** Wearing a red hat, Nora hiked uphill under bright sun without her water bottle.

**Target1:** Nora is well hydrated.

**Target2:** Nora is deeply thirsty.

Review: 14w / 14w; 4w / 4w. Matched irrelevant-change control adding a red hat.

### NP10a (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `dorm_sleep_vs_all_night` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sleep_to_rested` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14b`)

**Context1:** Eli slept soundly all night in his dorm room.

**Context2:** Eli stayed awake all night in his dorm room.

**Target1:** Eli feels well rested this morning.

**Target2:** Eli feels worn out this morning.

Review: 9w / 9w; 6w / 6w. Sound sleep vs staying awake; parent for NP10f and forward match for NP14b.

### NP10b (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `cafe_rest_vs_coffee_sacks` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate rested quietly for two hours before her evening cafe shift.

**Context2:** Kate hauled heavy sacks for two hours before her evening cafe shift.

**Target1:** Kate feels fresh and energetic.

**Target2:** Kate feels tired and drained.

Review: 11w / 12w; 5w / 5w. Quiet rest vs hauling sacks; parent for NP10g.

### NP10c (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `overnight_bus_sleep` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sleep_to_rested` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina slept soundly throughout the overnight train ride.

**Context2:** Amina stayed awake throughout the overnight train ride.

**Target1:** Amina feels refreshed by morning.

**Target2:** Amina feels exhausted by morning.

Review: 8w / 8w; 5w / 5w. Sound sleep vs staying awake on overnight train.

### NP10d (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `trail_camp_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`outdoor_nature` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Ali napped under the cedar shade while Hana chopped heavy firewood for camp.

**Context2:** Hana napped under the cedar shade while Ali chopped heavy firewood for camp.

**Target1:** Ali stays rested and calm.

**Target2:** Hana stays rested and calm.

Review: 13w / 13w; 5w / 5w. Exact word-bag binding control swapping who napped vs chopped firewood.

### NP10e (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `home_morning_nap` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi relaxed quietly at home for three straight hours.

**Context2:** Ravi scrubbed floors nonstop at home for three straight hours.

**Target1:** Ravi ends up nicely restored.

**Target2:** Ravi ends up completely drained.

Review: 9w / 10w; 5w / 5w. Quiet rest vs nonstop scrubbing at home.

### NP10f (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `dorm_sleep_vs_all_night` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`school_study` | regularity_id=`np_sleep_to_rested` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP10a` | parent=`NP10a`)

**Context1:** In his dorm room, Eli slept soundly all night.

**Context2:** In his dorm room, Eli stayed awake all night.

**Target1:** Eli feels well rested this morning.

**Target2:** Eli feels worn out this morning.

Review: 9w / 9w; 6w / 6w. Matched clause-order control of NP10a preserving exact context word bags.

### NP10g (skill=`consumption_and_satiation` | sub=`sleep_rest_and_exertion` | `cafe_rest_vs_coffee_sacks` | design=`event_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`np_exertion_to_fatigue` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`consumption_event` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP10b` | parent=`NP10b`)

**Context1:** Kate had rested quietly for two hours before her evening cafe shift.

**Context2:** Kate had hauled heavy sacks for two hours before her evening cafe shift.

**Target1:** Kate felt fresh and energetic.

**Target2:** Kate felt tired and drained.

Review: 12w / 13w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP11a (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `tram_sleet_vs_heated_booth` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14d`)

**Context1:** Ravi stood outside in freezing sleet waiting for the late tram.

**Context2:** Ravi stood inside a heated booth waiting for the late tram.

**Target1:** Ravi feels chilled to the bone.

**Target2:** Ravi feels cozy and warm.

Review: 11w / 11w; 6w / 5w. Freezing sleet vs heated booth; parent for NP11f and forward match for NP14d.

### NP11b (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `field_noon_sun_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara painted for hours under blazing noon sun.

**Context2:** Clara painted for hours under cool oak shade.

**Target1:** Clara turns hot and sweaty.

**Target2:** Clara stays cool and comfortable.

Review: 8w / 8w; 5w / 5w. Blazing sun vs cool oak shade; parent for NP11g.

### NP11c (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `lake_swim_vs_hot_shower` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Owen stepped into an icy lake right after his jog.

**Context2:** Owen stepped into a hot shower right after his jog.

**Target1:** Owen shivers with cold.

**Target2:** Owen warms right up.

Review: 10w / 10w; 4w / 4w. Icy lake vs hot shower.

### NP11d (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `winter_draft_vs_fireplace` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`binding_control` | setting=`household` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara sat beside the roaring fireplace while Ben sat beside the drafty window.

**Context2:** Ben sat beside the roaring fireplace while Zara sat beside the drafty window.

**Target1:** Zara stays pleasantly warm.

**Target2:** Ben stays pleasantly warm.

Review: 13w / 13w; 4w / 4w. Exact word-bag binding control swapping fireplace vs drafty window.

### NP11e (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `office_freezer_vs_patio` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam sorted boxes inside a freezing warehouse all morning.

**Context2:** Sam sorted boxes inside a hot greenhouse all morning.

**Target1:** Sam becomes freezing cold.

**Target2:** Sam becomes terribly overheated.

Review: 9w / 9w; 4w / 4w. Freezing warehouse vs hot greenhouse.

### NP11f (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `tram_sleet_vs_heated_booth` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP11a` | parent=`NP11a`)

**Context1:** Ravi stood outside in freezing sleet waiting for the late tram.

**Context2:** Ravi stood inside a heated booth waiting for the late tram.

**Target1:** Ravi feels icy cold inside.

**Target2:** Ravi feels comfortably warm inside.

Review: 11w / 11w; 5w / 5w. Matched target-synonym control replacing chilled / cozy.

### NP11g (skill=`consumption_and_satiation` | sub=`thermal_exposure_to_state` | `field_noon_sun_vs_shade` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`irrelevant_change` | irrelevant_change=`wooden_easel` | setting=`outdoor_nature` | regularity_id=`np_thermal_exposure` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP11b` | parent=`NP11b`)

**Context1:** Using a wooden easel, Clara painted for hours under blazing noon sun.

**Context2:** Using a wooden easel, Clara painted for hours under cool oak shade.

**Target1:** Clara turns hot and sweaty.

**Target2:** Clara stays cool and comfortable.

Review: 12w / 12w; 5w / 5w. Matched irrelevant-change control adding a wooden easel.

### NP12a (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `tight_boots_blisters` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Tight boots rubbed Priya's heels raw during her walk from the station.

**Context2:** Soft sneakers cushioned Priya's heels during her walk from the station.

**Target1:** Priya has painful blisters.

**Target2:** Priya has comfortable feet.

Review: 12w / 11w; 4w / 4w. Tight boots vs soft sneakers; parent for NP12f.

### NP12b (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `office_crates_back_strain` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Heavy crates strained Kenji's wrists all afternoon in the storeroom.

**Context2:** Light folders barely touched Kenji's wrists all afternoon in the storeroom.

**Target1:** Kenji has sore, aching wrists.

**Target2:** Kenji's wrists feel completely fine.

Review: 10w / 11w; 5w / 5w. Heavy crates vs light folders; parent for NP12g.

### NP12c (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `bench_shin_impact` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo slammed his bare shin hard against the steel bench by the field.

**Context2:** Leo steered his bare shin clear of the steel bench by the field.

**Target1:** Leo's shin feels bruised and sore.

**Target2:** Leo's shin feels completely fine.

Review: 13w / 13w; 6w / 5w. Blunt shin impact vs steering clear.

### NP12d (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `choir_shouting_throat` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia shouted nonstop throughout the long school rally.

**Context2:** Mia rested her voice throughout the long school rally.

**Target1:** Mia has a raw throat.

**Target2:** Mia has a comfortable throat.

Review: 8w / 9w; 5w / 5w. Vocal overuse vs quiet rest at school rally.

### NP12e (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `sunscreen_burn_exposure` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Jude lay under scorching midday sun at the beach for three hours.

**Context2:** Jude lay under cool umbrella shade at the beach for three hours.

**Target1:** Jude gets a stinging sunburn.

**Target2:** Jude keeps healthy skin.

Review: 12w / 12w; 5w / 4w. Scorching sun vs cool umbrella shade at beach.

### NP12f (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `tight_boots_blisters` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:4/4 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP12a` | parent=`NP12a`)

**Context1:** Tight boots had rubbed Priya's heels raw during her walk from the station.

**Context2:** Soft sneakers had cushioned Priya's heels during her walk from the station.

**Target1:** Priya had painful blisters.

**Target2:** Priya had comfortable feet.

Review: 13w / 12w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP12g (skill=`consumption_and_satiation` | sub=`physical_strain_and_impact_to_pain` | `office_crates_back_strain` | design=`strain_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | control=`clause_order` | clause_order=`reordered` | setting=`workplace` | regularity_id=`np_strain_to_pain` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP12b` | parent=`NP12b`)

**Context1:** In the storeroom, heavy crates strained Kenji's wrists all afternoon.

**Context2:** In the storeroom, light folders barely touched Kenji's wrists all afternoon.

**Target1:** Kenji has sore, aching wrists.

**Target2:** Kenji's wrists feel completely fine.

Review: 10w / 11w; 5w / 5w. Matched clause-order control of NP12b preserving exact context word bags.

### NP13a (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `stadium_sprint_vs_stroll` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sprint_breathless` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP14e`)

**Context1:** Hana sprinted up the stadium stairs without stopping.

**Context2:** Hana strolled up the stadium stairs without hurrying.

**Target1:** Hana is winded and breathless.

**Target2:** Hana breathes calmly and easily.

Review: 8w / 8w; 5w / 5w. Stair sprint vs stroll and their effects on breathing; parent for NP13g and forward match for NP14e.

### NP13b (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `office_stuffy_storeroom` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_stuffy_air_state` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa worked inside an airless storeroom for an hour.

**Context2:** Rosa worked inside a breezy storeroom for an hour.

**Target1:** Rosa grows lightheaded and stifled.

**Target2:** Rosa breathes easily and clearly.

Review: 9w / 9w; 5w / 5w. Respiratory facet 2: airless vs breezy storeroom.

### NP13c (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `winding_bus_reading` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_motion_nausea` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora read fine print during the bumpy bus ride.

**Context2:** Nora gazed straight ahead during the smooth bus ride.

**Target1:** Nora feels queasy and carsick.

**Target2:** Nora feels settled and steady.

Review: 9w / 9w; 5w / 5w. Visceral facet 1: reading on bumpy bus vs looking ahead on smooth bus; parent for NP13h.

### NP13d (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `fairground_spinning_ride` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_motion_nausea` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Omar spun wildly for five minutes on the playground swing.

**Context2:** Omar swayed gently for five minutes on the playground swing.

**Target1:** Omar becomes dizzy and nauseous.

**Target2:** Omar remains calm and balanced.

Review: 10w / 10w; 5w / 5w. Visceral facet 2: wild spinning vs gentle swaying swing.

### NP13e (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `campfire_smoke_eyes` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_smoke_eye_irritation` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Wood smoke blew into Eli's face beside the backyard fire pit.

**Context2:** Clean air blew into Eli's face beside the backyard fire pit.

**Target1:** Eli's eyes sting and water.

**Target2:** Eli's eyes feel comfortable.

Review: 11w / 11w; 5w / 4w. Irritation facet 1: wood smoke vs clean air beside fire pit.

### NP13f (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `scratchy_wool_scarf` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_skin_irritation` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A coarse wool scarf rubbed against Clara's bare neck while she worked.

**Context2:** A smooth cotton scarf rested against Clara's bare neck while she worked.

**Target1:** Clara's neck feels itchy and raw.

**Target2:** Clara's neck feels soft and fine.

Review: 12w / 12w; 6w / 6w. Irritation facet 2: coarse wool vs smooth cotton scarf.

### NP13g (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `stadium_sprint_vs_stroll` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`sport_recreation` | regularity_id=`np_sprint_breathless` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP13a` | parent=`NP13a`)

**Context1:** Hana sprinted up the stadium stairs without stopping.

**Context2:** Hana strolled up the stadium stairs without hurrying.

**Target1:** Hana gasps for breath now.

**Target2:** Hana breathes effortlessly right now.

Review: 8w / 8w; 5w / 5w. Matched target-synonym control replacing winded/breathless.

### NP13h (skill=`consumption_and_satiation` | sub=`respiratory_visceral_and_irritant_exposure` | `winding_bus_reading` | design=`exposure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`irrelevant_change` | irrelevant_change=`brown_bag` | setting=`street_transit` | regularity_id=`np_motion_nausea` | queried_property=`bodily_state` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP13c` | parent=`NP13c`)

**Context1:** Holding a brown bag, Nora read fine print during the bumpy bus ride.

**Context2:** Holding a brown bag, Nora gazed straight ahead during the smooth bus ride.

**Target1:** Nora feels queasy and carsick.

**Target2:** Nora feels settled and steady.

Review: 13w / 13w; 5w / 5w. Matched irrelevant-change control adding a brown bag.

### NP14a (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `full_vs_starved_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/5 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP08a`)

**Context1:** Ben feels completely full at the kitchen table this evening.

**Context2:** Ben feels completely starved at the kitchen table this evening.

**Target1:** Ben recently ate a large meal.

**Target2:** Ben recently went without food.

Review: 10w / 10w; 6w / 5w. One-word minimal pair full vs starved; parent for NP14f and cross-direction match for NP08a.

### NP14b (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `groggy_vs_alert_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:7/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_sleep_to_rested` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP10a`)

**Context1:** Zara feels groggy at her office desk all morning.

**Context2:** Zara feels alert at her office desk all morning.

**Target1:** Zara got very little sleep last night.

**Target2:** Zara slept well last night.

Review: 9w / 9w; 7w / 5w. One-word minimal pair groggy vs alert; cross-direction match for NP10a.

### NP14c (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `parched_vs_hydrated_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_drink_to_hydration` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP09a`)

**Context1:** Kate feels parched and dry-mouthed behind the counter this afternoon.

**Context2:** Kate feels refreshed and hydrated behind the counter this afternoon.

**Target1:** Kate barely drank any water today.

**Target2:** Kate drank plenty of water today.

Review: 10w / 10w; 6w / 6w. Tight minimal pair reverse thirst diagnosis; cross-direction match for NP09a.

### NP14d (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `chilled_vs_warm_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP11a`)

**Context1:** Omar shivers with freezing hands just after arriving at the station.

**Context2:** Omar smiles with warm hands just after arriving at the station.

**Target1:** Omar walked through cold wind outside.

**Target2:** Omar rode inside a heated bus.

Review: 11w / 11w; 6w / 6w. Minimal pair reverse thermal diagnosis; parent for NP14g and cross-direction match for NP11a.

### NP14e (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `winded_vs_calm_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`np_sprint_breathless` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP13a`)

**Context1:** Priya stands breathless just outside the top classroom door.

**Context2:** Priya stands calm just outside the top classroom door.

**Target1:** Priya sprinted quickly up the stairs.

**Target2:** Priya walked slowly up the stairs.

Review: 9w / 9w; 6w / 6w. Minimal pair reverse breathlessness diagnosis; cross-direction match for NP13a.

### NP14f (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `full_vs_starved_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:7/6 | control=`tense` | tense=`past` | setting=`household` | regularity_id=`np_eat_to_fullness` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP14a` | parent=`NP14a`)

**Context1:** Ben felt completely full at the kitchen table that evening.

**Context2:** Ben felt completely starved at the kitchen table that evening.

**Target1:** Ben had recently eaten a large meal.

**Target2:** Ben had recently gone without food.

Review: 10w / 10w; 7w / 6w. Matched past-tense control updating both contexts and targets.

### NP14g (skill=`consumption_and_satiation` | sub=`reverse_satiation_diagnosis` | `chilled_vs_warm_reverse` | design=`state_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_thermal_exposure` | queried_property=`action` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP14d` | parent=`NP14d`)

**Context1:** Omar shivers with freezing hands just after arriving at the station.

**Context2:** Omar smiles with warm hands just after arriving at the station.

**Target1:** Omar stood in icy air outside.

**Target2:** Omar stayed in warm shelter inside.

Review: 11w / 11w; 6w / 6w. Matched target-synonym control of NP14d.

### NP15a (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `station_rain_vs_dry_umbrella` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_precipitation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18a`)

**Context1:** Heavy rain pours across the street as Nora steps out of the station.

**Context2:** Dry overcast air hangs across the street as Nora steps out of the station.

**Target1:** Nora needs an umbrella right now.

**Target2:** Nora does not need an umbrella.

Review: 13w / 14w; 6w / 6w. Pure precipitation contrast (rain vs dry overcast, no sunglasses); parent for NP15g and forward match for NP18a.

### NP15b (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `trail_dark_vs_daylight_flashlight` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_sit_darkness` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18b`)

**Context1:** Pitch darkness covers the forest path as Owen starts walking back to camp.

**Context2:** Clear morning daylight covers the forest path as Owen starts walking back to camp.

**Target1:** Owen needs a bright flashlight.

**Target2:** Owen does not need a flashlight.

Review: 13w / 14w; 5w / 6w. Darkness vs clear daylight on forest path; forward match for NP18b.

### NP15c (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `field_glare_vs_clouds_sunglasses` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/12, T:5/5 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sit_solar_glare` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Blinding sun glare reflects off the tennis court as Ravi walks out to play.

**Context2:** Grey clouds shade the tennis court as Ravi walks out to play.

**Target1:** Ravi would like dark sunglasses.

**Target2:** Ravi does not need sunglasses.

Review: 14w / 12w; 5w / 5w. Dedicated solar glare contrast with sunglasses; parent for NP15h.

### NP15d (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `trail_mud_vs_dry_boots` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_sit_terrain` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Thick mud coats the trail before Zara leaves the cabin porch.

**Context2:** Dry gravel lines the trail before Zara leaves the cabin porch.

**Target1:** Zara wants sturdy waterproof boots.

**Target2:** Zara wants light canvas shoes.

Review: 11w / 11w; 5w / 5w. Muddy vs dry gravel terrain footwear choice.

### NP15e (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `office_jackhammers_earplugs` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_noise` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Loud drills roar outside the office window while Ben checks budgets.

**Context2:** Calm silence sits outside the office window while Ben checks budgets.

**Target1:** Ben hopes for quiet earplugs.

**Target2:** Ben does not need earplugs.

Review: 11w / 11w; 5w / 5w. Ambient drilling noise vs calm silence at office.

### NP15f (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `stop_gusty_wind_shelter` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_wind_dust` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Dusty wind whips across the bus stop while Ali waits.

**Context2:** Calm air drifts across the bus stop while Ali waits.

**Target1:** Ali craves an indoor shelter.

**Target2:** Ali is fine waiting outside.

Review: 10w / 10w; 5w / 5w. Gusty blowing dust vs calm air at bus stop.

### NP15g (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `station_rain_vs_dry_umbrella` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`np_sit_precipitation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP15a` | parent=`NP15a`)

**Context1:** As Nora steps out of the station, heavy rain pours across the street.

**Context2:** As Nora steps out of the station, dry overcast air hangs across the street.

**Target1:** Nora needs an umbrella right now.

**Target2:** Nora does not need an umbrella.

Review: 13w / 14w; 6w / 6w. Matched clause-order control of NP15a preserving exact context word bags.

### NP15h (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `field_glare_vs_clouds_sunglasses` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/12, T:5/5 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_sit_solar_glare` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP15c` | parent=`NP15c`)

**Context1:** Blinding sun glare reflected off the tennis court as Ravi walked out to play.

**Context2:** Grey clouds shaded the tennis court as Ravi walked out to play.

**Target1:** Ravi wanted dark sunglasses then.

**Target2:** Ravi needed no sunglasses then.

Review: 14w / 12w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP15i (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `rain_patio_vs_indoor_seating` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/11, T:7/7 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_rain_shelter` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18h`)

**Context1:** Heavy rain starts pouring down across the cafe patio just as Clara arrives.

**Context2:** Clear air settles across the cafe patio just as Clara arrives.

**Target1:** Clara hopes to sit inside the cafe.

**Target2:** Clara hopes to sit on the patio.

Review: 13w / 11w; 7w / 7w. Non-cliche rain contrast (indoor vs patio seating); parent for NP15l and forward match for NP18h.

### NP15j (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `rain_window_shut_vs_open` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_sit_rain_window` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Heavy rain taps against the panes while Sam reads upstairs.

**Context2:** Dry air drifts against the panes while Sam reads upstairs.

**Target1:** Sam wants the bedroom windows shut.

**Target2:** Sam wants the bedroom windows open.

Review: 10w / 10w; 6w / 6w. Rain vs dry breeze for bedroom windows.

### NP15k (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `dusk_lamp_on_vs_off` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_darkness` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Dim dusk darkens the study room rapidly while Owen reads small print.

**Context2:** Bright daylight fills the study room evenly while Owen reads small print.

**Target1:** Owen would like the desk lamp on.

**Target2:** Owen does not need the desk lamp.

Review: 12w / 12w; 7w / 7w. Indoor darkness beyond flashlight using desk lamp.

### NP15l (skill=`situational_desirability` | sub=`physical_environment_and_weather` | `rain_patio_vs_indoor_seating` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:7/7 | control=`irrelevant_change` | irrelevant_change=`woven_bag` | setting=`shop_cafe` | regularity_id=`np_sit_rain_shelter` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP15i` | parent=`NP15i`)

**Context1:** Carrying a woven bag, Clara sees heavy rain pouring across the cafe patio.

**Context2:** Carrying a woven bag, Clara sees clear air across the cafe patio.

**Target1:** Clara hopes to sit inside the cafe.

**Target2:** Clara hopes to sit on the patio.

Review: 13w / 12w; 7w / 7w. Matched irrelevant-change control adding a woven bag.

### NP16a (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `office_deadline_vs_party` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_focus_social` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Sam has an urgent client report at the office.

**Context2:** Sam has a lively team party at the office.

**Target1:** Sam prefers a quiet private room.

**Target2:** Sam prefers a lively shared lounge.

Review: 9w / 9w; 6w / 6w. Urgent focus vs lively party at office; parent for NP16f.

### NP16b (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `fence_paint_vs_formal_dinner` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_sit_formality` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18d`)

**Context1:** Clara gets ready to paint a messy fence at her house.

**Context2:** Clara gets ready to host a formal dinner at her house.

**Target1:** Clara wants an old work shirt.

**Target2:** Clara wants a clean dress shirt.

Review: 11w / 11w; 6w / 6w. Messy chore vs formal dinner attire; parent for NP16g and forward match for NP18d.

### NP16c (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `cafe_rush_vs_leisure` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_urgency` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18c`)

**Context1:** Jude has only three minutes left inside the cafe before his flight.

**Context2:** Jude has two whole hours left inside the cafe before his flight.

**Target1:** Jude hopes for a fast coffee to go.

**Target2:** Jude hopes for a slow pot of tea.

Review: 12w / 12w; 8w / 8w. Tight time urgency vs free hours; forward match for NP18c.

### NP16d (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `lab_glass_vs_aprons` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_fragility` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Fragile glass beakers must travel across campus before Leo starts lab class.

**Context2:** Sturdy cotton aprons must travel across campus before Leo starts lab class.

**Target1:** Leo needs a padded wooden crate.

**Target2:** Leo is fine using a tote.

Review: 12w / 12w; 6w / 6w. Fragile glassware vs durable folded cloth transport.

### NP16e (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `soup_pot_group_size` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/5 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_sit_group_scale` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Omar begins cooking soup for eight guests at home.

**Context2:** Omar begins cooking soup just for himself at home.

**Target1:** Omar needs the large stock pot.

**Target2:** Omar needs the small saucepan.

Review: 9w / 9w; 6w / 5w. Cooking soup for eight guests vs solo meal.

### NP16f (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `office_deadline_vs_party` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`workplace` | regularity_id=`np_sit_focus_social` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP16a` | parent=`NP16a`)

**Context1:** Sam has an urgent client report at the office.

**Context2:** Sam has a lively team party at the office.

**Target1:** Sam wishes for a quiet workspace.

**Target2:** Sam wishes for an open gathering.

Review: 9w / 9w; 6w / 6w. Matched target-synonym control replacing prefers.

### NP16g (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `fence_paint_vs_formal_dinner` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`irrelevant_change` | irrelevant_change=`friday_note` | setting=`household` | regularity_id=`np_sit_formality` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP16b` | parent=`NP16b`)

**Context1:** On a cloudy evening, Clara gets ready to paint a messy fence at her house.

**Context2:** On a cloudy evening, Clara gets ready to host a formal dinner at her house.

**Target1:** Clara wants an old work shirt.

**Target2:** Clara wants a clean dress shirt.

Review: 15w / 15w; 6w / 6w. Matched irrelevant-change control adding evening weather.

### NP16h (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `confidential_salary_vs_casual_chat` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_privacy` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18i`)

**Context1:** Nora plans to discuss private salary records with a coworker at lunch.

**Context2:** Nora plans to discuss casual weekend news with a coworker at lunch.

**Target1:** Nora would like a closed private office.

**Target2:** Nora would like an open cafe table.

Review: 12w / 12w; 7w / 7w. Confidentiality vs casual chat space choice; forward match for NP18i.

### NP16i (skill=`situational_desirability` | sub=`task_goal_and_social_context` | `loud_trumpet_vs_silent_reading` | design=`task_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_noise_space` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** A loud brass trumpet waits for Leo to practice scales before class.

**Context2:** A quiet history chapter waits for Leo to read before class.

**Target1:** Leo wants an isolated practice room.

**Target2:** Leo is fine in the lounge.

Review: 12w / 11w; 6w / 6w. Loud instrument practice vs silent reading room choice.

### NP17a (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `notebook_last_page_vs_spare` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_sit_consumable` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli has zero blank pages left inside his bag before class.

**Context2:** Eli has three fresh notebooks left inside his bag before class.

**Target1:** Eli needs a fresh notebook today.

**Target2:** Eli does not need another notebook.

Review: 11w / 11w; 6w / 6w. Depleted last page vs surplus fresh notebooks.

### NP17b (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `phone_battery_trip` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_battery` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP18e`)

**Context1:** Maya's phone battery is nearly dead just before her long train trip.

**Context2:** Maya's phone battery is completely full just before her long train trip.

**Target1:** Maya hopes for a phone charger.

**Target2:** Maya does not need a charger.

Review: 12w / 12w; 6w / 6w. Dead vs fully charged phone before trip; parent for NP17f and forward match for NP18e.

### NP17c (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `bike_flat_vs_firm_tire` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sit_equipment` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hana's bicycle has a completely flat front tire at the trail rack.

**Context2:** Hana's bicycle has a firmly inflated front tire at the trail rack.

**Target1:** Hana needs a bicycle air pump.

**Target2:** Hana does not need an air pump.

Review: 12w / 12w; 6w / 7w. Flat vs inflated bicycle tire; parent for NP17g.

### NP17d (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `cafe_soup_missing_spoon` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_complement` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Hot soup arrives on Rosa's cafe table without any spoon beside the bowl.

**Context2:** Hot soup arrives on Rosa's cafe table with a clean spoon beside the bowl.

**Target1:** Rosa would like a soup spoon.

**Target2:** Rosa does not need a spoon.

Review: 13w / 14w; 6w / 6w. Missing vs present complementary soup spoon.

### NP17e (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `office_bag_overflow` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_sit_capacity` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Priya's small briefcase overflows with extra binders during the office move.

**Context2:** Priya's large briefcase easily fits extra binders during the office move.

**Target1:** Priya wants an extra carry tote.

**Target2:** Priya does not need another bag.

Review: 11w / 11w; 6w / 6w. Overflowing small briefcase vs roomy large briefcase.

### NP17f (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `phone_battery_trip` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`street_transit` | regularity_id=`np_sit_battery` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP17b` | parent=`NP17b`)

**Context1:** Just before her long train trip, Maya's phone battery is nearly dead.

**Context2:** Just before her long train trip, Maya's phone battery is completely full.

**Target1:** Maya hopes for a phone charger.

**Target2:** Maya does not need a charger.

Review: 12w / 12w; 6w / 6w. Matched clause-order control of NP17b preserving exact context word bags.

### NP17g (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `bike_flat_vs_firm_tire` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_sit_equipment` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP17c` | parent=`NP17c`)

**Context1:** Hana's bicycle had a completely flat front tire at the trail rack.

**Context2:** Hana's bicycle had a firmly inflated front tire at the trail rack.

**Target1:** Hana needed a bicycle air pump.

**Target2:** Hana did not need a pump.

Review: 12w / 12w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP17h (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `travel_perishable_groceries` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_sit_perishability` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa shops for groceries with an empty fridge before leaving home on a weeklong trip.

**Context2:** Rosa shops for groceries with an empty fridge before staying home for a full week.

**Target1:** Rosa plans to skip fresh milk.

**Target2:** Rosa would like some fresh milk.

Review: 15w / 15w; 6w / 6w. Perishability before travel vs staying home; parent for NP17k.

### NP17i (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `low_fuel_vs_full_tank` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_sit_fuel` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** The fuel needle rests near empty before Omar begins a long highway drive.

**Context2:** The fuel needle rests completely full before Omar begins a long highway drive.

**Target1:** Omar needs a quick gas stop.

**Target2:** Omar does not need gas now.

Review: 13w / 13w; 6w / 6w. Empty vs full gas tank before long drive.

### NP17j (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `duplicate_rain_jacket` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_sit_duplicate` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ben already has a sturdy rain jacket ready for his hike.

**Context2:** Ben no longer has a rain jacket ready for his hike.

**Target1:** Ben does not want another jacket.

**Target2:** Ben hopes for a new jacket.

Review: 11w / 11w; 6w / 6w. Already-owned duplicate vs missing gear.

### NP17k (skill=`situational_desirability` | sub=`resource_scarcity_and_marginal_value` | `travel_perishable_groceries` | design=`resource_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`shop_cafe` | regularity_id=`np_sit_perishability` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP17h` | parent=`NP17h`)

**Context1:** Rosa shops for groceries with an empty fridge before leaving home on a weeklong trip.

**Context2:** Rosa shops for groceries with an empty fridge before staying home for a full week.

**Target1:** Rosa prefers skipping fresh produce.

**Target2:** Rosa prefers buying fresh produce.

Review: 15w / 15w; 5w / 5w. Matched target-synonym control replacing fresh milk with fresh produce.

### NP18a (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `umbrella_rain_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`np_sit_precipitation` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP15a`)

**Context1:** Kate eagerly grabs a big umbrella and raincoat before leaving the porch.

**Context2:** Kate leaves the umbrella and raincoat on the rack before leaving the porch.

**Target1:** Rain is pouring outside right now.

**Target2:** The weather stays dry right now.

Review: 12w / 13w; 6w / 6w. Reverse precipitation diagnosis; cross-direction match for NP15a.

### NP18b (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `headlamp_dark_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`np_sit_darkness` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP15b`)

**Context1:** Leo urgently asks for a strong headlamp before walking up the trail.

**Context2:** Leo turns down the offered headlamp before walking up the trail.

**Target1:** The trail ahead is dark.

**Target2:** The trail ahead is bright.

Review: 12w / 11w; 5w / 5w. Reverse darkness diagnosis; cross-direction match for NP15b.

### NP18c (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `coffee_urgency_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_sit_urgency` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP16c`)

**Context1:** Kenji asks the cafe clerk for a fast coffee to go.

**Context2:** Kenji asks the cafe clerk for a slow pot of tea.

**Target1:** Kenji is in a hurry today.

**Target2:** Kenji has plenty of free time.

Review: 11w / 11w; 6w / 6w. Reverse urgency diagnosis; parent for NP18f and cross-direction match for NP16c.

### NP18d (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `smock_vs_blazer_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_sit_formality` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP16b`)

**Context1:** Mia asks for a stained smock before walking into the workroom.

**Context2:** Mia asks for a pressed blazer before walking into the workroom.

**Target1:** Mia faces a messy chore.

**Target2:** Mia faces a formal meeting.

Review: 11w / 11w; 5w / 5w. Reverse task formality diagnosis; cross-direction match for NP16b.

### NP18e (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `charger_battery_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`reverse_diagnostic` | setting=`school_study` | regularity_id=`np_sit_battery` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP17b`)

**Context1:** Amina eagerly asks for a spare phone charger during study hall.

**Context2:** Amina politely refuses a spare phone charger during study hall.

**Target1:** Amina's battery is nearly dead.

**Target2:** Amina's battery is well charged.

Review: 11w / 10w; 5w / 5w. Reverse battery scarcity diagnosis; parent for NP18g and cross-direction match for NP17b.

### NP18f (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `coffee_urgency_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`np_sit_urgency` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP18c` | parent=`NP18c`)

**Context1:** Kenji asked the cafe clerk for a fast coffee to go.

**Context2:** Kenji asked the cafe clerk for a slow pot of tea.

**Target1:** Kenji was in a hurry then.

**Target2:** Kenji had plenty of free time.

Review: 11w / 11w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP18g (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `charger_battery_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/10, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`school_study` | regularity_id=`np_sit_battery` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP18e` | parent=`NP18e`)

**Context1:** Amina eagerly asks for a spare phone charger during study hall.

**Context2:** Amina politely refuses a spare phone charger during study hall.

**Target1:** Amina's phone is almost empty.

**Target2:** Amina's phone is fully powered.

Review: 11w / 10w; 5w / 5w. Matched target-synonym control replacing battery phrasing.

### NP18h (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `patio_move_inside_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`np_sit_rain_shelter` | queried_property=`circumstance` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP15i`)

**Context1:** Maya wants to move inside from the cafe patio right now.

**Context2:** Maya wants to stay outside on the cafe patio right now.

**Target1:** A rainstorm just started outside.

**Target2:** The evening stays dry outside.

Review: 11w / 11w; 5w / 5w. Reverse rain shelter diagnosis; cross-direction match for NP15i.

### NP18i (skill=`situational_desirability` | sub=`reverse_situational_desirability_diagnosis` | `shut_door_privacy_reverse` | design=`desire_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_sit_privacy` | queried_property=`goal` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP16h`)

**Context1:** Jude shuts the office door and speaks softly with a coworker.

**Context2:** Jude opens the office door and speaks loudly with a coworker.

**Target1:** Jude raises a private matter.

**Target2:** Jude shares casual news.

Review: 11w / 11w; 5w / 4w. Reverse confidentiality diagnosis; cross-direction match for NP16h.

### NP19a (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `cafe_spicy_vs_mild` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22a`)

**Context1:** Maya strongly prefers spicy food over mild food whenever she orders lunch at the cafe.

**Context2:** Maya strongly prefers mild food over spicy food whenever she orders lunch at the cafe.

**Target1:** Maya would like the fiery chili.

**Target2:** Maya would like the cream soup.

Review: 15w / 15w; 6w / 6w. Explicit spicy vs mild preference mapped to novel dish; parent for NP19g and forward match for NP22a.

### NP19b (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `campus_mystery_vs_bio` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_pref_books` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo strongly favors mysteries over biographies when choosing books on campus.

**Context2:** Leo strongly favors biographies over mysteries when choosing books on campus.

**Target1:** Leo wants the detective novel.

**Target2:** Leo wants the life story.

Review: 11w / 11w; 5w / 5w. Explicit mysteries vs biographies preference mapped to novel titles; parent for NP19h.

### NP19c (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `office_quiet_vs_crowds` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_pref_quiet_crowds` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22b`)

**Context1:** Sam always enjoys quiet rooms more than big crowds when picking a workspace at the office.

**Context2:** Sam always enjoys big crowds more than quiet rooms when picking a workspace at the office.

**Target1:** Sam hopes for a silent corner desk.

**Target2:** Sam hopes for a busy open hall.

Review: 16w / 16w; 7w / 7w. Quiet rooms vs big crowds at office; parent for NP19i and forward match for NP22b.

### NP19d (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `home_bold_vs_muted_colors` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/7 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_pref_colors` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara loves bright colors more than muted tones when decorating her living room.

**Context2:** Clara loves muted tones more than bright colors when decorating her living room.

**Target1:** Clara would like the crimson rug.

**Target2:** Clara would like the pale beige rug.

Review: 13w / 13w; 6w / 7w. Bright vs muted color decor preference.

### NP19e (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `trail_rugged_vs_flat` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_pref_trails` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22c`)

**Context1:** Omar favors rugged trails over flat paths whenever he picks a hike outside.

**Context2:** Omar favors flat paths over rugged trails whenever he picks a hike outside.

**Target1:** Omar craves the steep forest climb.

**Target2:** Omar craves the level paved walk.

Review: 13w / 13w; 6w / 6w. Rugged trails vs flat paths outdoor preference; forward match for NP22c.

### NP19f (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `gym_team_vs_solo` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`sport_recreation` | regularity_id=`np_pref_team_solo` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22f`)

**Context1:** Hana loves team sports more than solo workouts whenever she signs up at the gym.

**Context2:** Hana loves solo workouts more than team sports whenever she signs up at the gym.

**Target1:** Hana hopes for the group soccer match.

**Target2:** Hana hopes for the solo lap swim.

Review: 15w / 15w; 7w / 7w. Team sports vs solo workouts preference; forward match for NP22f.

### NP19g (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `cafe_spicy_vs_mild` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`clause_order` | clause_order=`reordered` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP19a` | parent=`NP19a`)

**Context1:** Whenever she orders lunch at the cafe, Maya strongly prefers spicy food over mild food.

**Context2:** Whenever she orders lunch at the cafe, Maya strongly prefers mild food over spicy food.

**Target1:** Maya would like the fiery chili.

**Target2:** Maya would like the cream soup.

Review: 15w / 15w; 6w / 6w. Matched clause-order control of NP19a preserving exact context word bags.

### NP19h (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `campus_mystery_vs_bio` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`tense` | tense=`past` | setting=`school_study` | regularity_id=`np_pref_books` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP19b` | parent=`NP19b`)

**Context1:** Leo strongly favored mysteries over biographies when choosing books on campus.

**Context2:** Leo strongly favored biographies over mysteries when choosing books on campus.

**Target1:** Leo wanted the detective novel.

**Target2:** Leo wanted the life story.

Review: 11w / 11w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP19i (skill=`personal_preferences` | sub=`category_and_attribute_preferences` | `office_quiet_vs_crowds` | design=`preference_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`irrelevant_change` | irrelevant_change=`green_mug` | setting=`workplace` | regularity_id=`np_pref_quiet_crowds` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP19c` | parent=`NP19c`)

**Context1:** Holding a green mug, Sam enjoys quiet rooms more than big crowds when picking an office workspace.

**Context2:** Holding a green mug, Sam enjoys big crowds more than quiet rooms when picking an office workspace.

**Target1:** Sam hopes for a silent corner desk.

**Target2:** Sam hopes for a busy open hall.

Review: 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a green mug.

### NP20a (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `tart_vs_chocolate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`shop_cafe` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Priya prefers tart fruit while Sam prefers rich chocolate beside a lemon tart.

**Context2:** Sam prefers tart fruit while Priya prefers rich chocolate beside a lemon tart.

**Target1:** Priya wants the lemon tart.

**Target2:** Sam wants the lemon tart.

Review: 13w / 13w; 5w / 5w. Exact word-bag agent binding with lemon tart; parent for NP20g.

### NP20b (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `alone_vs_chatter_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`workplace` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Nora enjoys working alone while Ben enjoys team chatter beside a private booth.

**Context2:** Ben enjoys working alone while Nora enjoys team chatter beside a private booth.

**Target1:** Nora wants the private booth.

**Target2:** Ben wants the private booth.

Review: 13w / 13w; 5w / 5w. Exact word-bag agent binding at office; parent for NP20h.

### NP20c (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `aisle_vs_window_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`street_transit` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Eli favors open aisles while Kate favors passing views beside a window seat.

**Context2:** Kate favors open aisles while Eli favors passing views beside a window seat.

**Target1:** Kate hopes for the window seat.

**Target2:** Eli hopes for the window seat.

Review: 13w / 13w; 6w / 6w. Exact word-bag agent binding on train seat; parent for NP20i.

### NP20d (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `comedy_vs_drama_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`school_study` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar loves light comedies while Mia loves serious dramas beside a funny play.

**Context2:** Mia loves light comedies while Omar loves serious dramas beside a funny play.

**Target1:** Omar would like the funny play.

**Target2:** Mia would like the funny play.

Review: 13w / 13w; 6w / 6w. Exact word-bag agent binding for theater tickets.

### NP20e (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `floral_vs_unscented_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`binding_control` | setting=`household` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Rosa likes floral scents while Leo likes unscented air beside a rose candle.

**Context2:** Leo likes floral scents while Rosa likes unscented air beside a rose candle.

**Target1:** Rosa wants the rose candle.

**Target2:** Leo wants the rose candle.

Review: 13w / 13w; 5w / 5w. Exact word-bag agent binding for floral candle.

### NP20f (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `puzzle_vs_race_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`sport_recreation` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara appreciates relaxed puzzles while Owen appreciates fast races beside a jigsaw box.

**Context2:** Owen appreciates relaxed puzzles while Zara appreciates fast races beside a jigsaw box.

**Target1:** Zara would like the jigsaw box.

**Target2:** Owen would like the jigsaw box.

Review: 13w / 13w; 6w / 6w. Exact word-bag agent binding for puzzle vs race taste.

### NP20g (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `tart_vs_chocolate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`shop_cafe` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP20a` | parent=`NP20a`)

**Context1:** Beside a lemon tart, Sam prefers rich chocolate while Priya prefers tart fruit.

**Context2:** Beside a lemon tart, Priya prefers rich chocolate while Sam prefers tart fruit.

**Target1:** Priya wants the lemon tart.

**Target2:** Sam wants the lemon tart.

Review: 13w / 13w; 5w / 5w. Matched mention-order control of NP20a preserving exact context word bags.

### NP20h (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `alone_vs_chatter_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`workplace` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP20b` | parent=`NP20b`)

**Context1:** Nora enjoys working alone while Ben enjoys team chatter beside a private booth.

**Context2:** Ben enjoys working alone while Nora enjoys team chatter beside a private booth.

**Target1:** Nora wishes for the private booth.

**Target2:** Ben wishes for the private booth.

Review: 13w / 13w; 6w / 6w. Matched target-synonym control replacing wants.

### NP20i (skill=`personal_preferences` | sub=`contrasting_agent_preferences` | `aisle_vs_window_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | setting=`street_transit` | regularity_id=`np_pref_agent_binding` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP20c` | parent=`NP20c`)

**Context1:** Eli favored open aisles while Kate favored passing views beside a window seat.

**Context2:** Kate favored open aisles while Eli favored passing views beside a window seat.

**Target1:** Kate hoped for the window seat.

**Target2:** Eli hoped for the window seat.

Review: 13w / 13w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP21a (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `skybridge_heights_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | regularity_id=`np_pref_heights` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22d`)

**Context1:** Eli deeply dreads high ledges when crossing a tall glass skybridge.

**Context2:** Eli deeply loves high ledges when crossing a tall glass skybridge.

**Target1:** Eli wants to avoid the skybridge.

**Target2:** Eli would like crossing the skybridge.

Review: 11w / 11w; 6w / 6w. Height aversion vs enjoyment on glass skybridge; forward match for NP22d.

### NP21b (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `horror_film_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/6 | tier=`simple_baseline` | setting=`household` | regularity_id=`np_pref_horror` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Kate dislikes scary suspense stories whenever friends pick a movie at home.

**Context2:** Kate enjoys scary suspense stories whenever friends pick a movie at home.

**Target1:** Kate wants to skip the horror film.

**Target2:** Kate would like the horror film.

Review: 12w / 12w; 7w / 6w. Suspense aversion vs enjoyment at movie night; parent for NP21g.

### NP21c (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `bitter_espresso_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/5 | tier=`simple_baseline` | setting=`shop_cafe` | regularity_id=`np_pref_bitter_coffee` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP22e`)

**Context1:** Jude hates bitter roasts while looking at black espresso at the cafe.

**Context2:** Jude savors bitter roasts while looking at black espresso at the cafe.

**Target1:** Jude plans to pass on the espresso.

**Target2:** Jude craves the black espresso.

Review: 12w / 12w; 7w / 5w. Bitter roast aversion vs enjoyment; parent for NP21h and forward match for NP22e.

### NP21d (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `office_mixer_crowd_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`workplace` | regularity_id=`np_pref_crowd_aversion` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina detests noisy crowds before the packed office mixer.

**Context2:** Amina welcomes noisy crowds before the packed office mixer.

**Target1:** Amina hopes to skip the mixer.

**Target2:** Amina hopes to join the mixer.

Review: 9w / 9w; 6w / 6w. Noisy crowd aversion vs enjoyment; parent for NP21i.

### NP21e (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `dark_cave_tour_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`outdoor_nature` | regularity_id=`np_pref_caves` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi avoids tight dark caves before signing up for the park cavern tour.

**Context2:** Ravi seeks tight dark caves before signing up for the park cavern tour.

**Target1:** Ravi wants to decline the tour.

**Target2:** Ravi wants to join the tour.

Review: 13w / 13w; 6w / 6w. Enclosed cave aversion vs enjoyment on park tour.

### NP21f (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `study_loud_music_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/7 | tier=`simple_baseline` | setting=`school_study` | regularity_id=`np_pref_music_study` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia dislikes loud music while studying beside a booming radio in her dorm.

**Context2:** Mia likes loud music while studying beside a booming radio in her dorm.

**Target1:** Mia wishes to mute the radio.

**Target2:** Mia wants to keep the radio on.

Review: 13w / 13w; 6w / 7w. Loud study music aversion vs enjoyment.

### NP21g (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `horror_film_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/6 | control=`clause_order` | clause_order=`reordered` | setting=`household` | regularity_id=`np_pref_horror` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP21b` | parent=`NP21b`)

**Context1:** Whenever friends pick a movie at home, Kate dislikes scary suspense stories.

**Context2:** Whenever friends pick a movie at home, Kate enjoys scary suspense stories.

**Target1:** Kate wants to skip the horror film.

**Target2:** Kate would like the horror film.

Review: 12w / 12w; 7w / 6w. Matched clause-order control of NP21b preserving exact context word bags.

### NP21h (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `bitter_espresso_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/6 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`shop_cafe` | regularity_id=`np_pref_bitter_coffee` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP21c` | parent=`NP21c`)

**Context1:** Jude hates bitter roasts while looking at black espresso at the cafe.

**Context2:** Jude savors bitter roasts while looking at black espresso at the cafe.

**Target1:** Jude hopes to avoid the black espresso.

**Target2:** Jude wants the plain black espresso.

Review: 12w / 12w; 7w / 6w. Matched target-synonym control of NP21c.

### NP21i (skill=`personal_preferences` | sub=`personal_aversions_and_avoidance` | `office_mixer_crowd_aversion` | design=`aversion_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`irrelevant_change` | irrelevant_change=`blue_badge` | setting=`workplace` | regularity_id=`np_pref_crowd_aversion` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP21d` | parent=`NP21d`)

**Context1:** Wearing a blue badge, Amina detests noisy crowds before the packed office mixer.

**Context2:** Wearing a blue badge, Amina welcomes noisy crowds before the packed office mixer.

**Target1:** Amina hopes to skip the mixer.

**Target2:** Amina hopes to join the mixer.

Review: 13w / 13w; 6w / 6w. Matched irrelevant-change control adding a blue badge.

### NP22a (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekly_chili_vs_soup_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`reverse_diagnostic` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19a`)

**Context1:** Every week, when both cost the same, Maya freely picks fiery chili at lunch.

**Context2:** Every week, when both cost the same, Maya freely picks mild soup at lunch.

**Target1:** Maya prefers spicy food over mild food.

**Target2:** Maya prefers mild food over spicy food.

Review: 14w / 14w; 7w / 7w. Repeated equal-price lunch choice; parent for NP22g and cross-direction match for NP19a.

### NP22b (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `daily_booth_vs_lounge_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | tier=`reverse_diagnostic` | setting=`workplace` | regularity_id=`np_pref_quiet_crowds` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19c`)

**Context1:** Every day, with both seats open, Sam freely chooses the silent corner booth.

**Context2:** Every day, with both seats open, Sam freely chooses the crowded open lounge.

**Target1:** Sam favors quiet rooms over big crowds.

**Target2:** Sam favors big crowds over quiet rooms.

Review: 13w / 13w; 7w / 7w. Repeated equal-access seat choice; cross-direction match for NP19c.

### NP22c (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekend_trail_vs_track_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`reverse_diagnostic` | setting=`outdoor_nature` | regularity_id=`np_pref_trails` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19e`)

**Context1:** Every weekend, with both nearby, Omar freely selects the steep forest trail.

**Context2:** Every weekend, with both nearby, Omar freely selects the flat paved track.

**Target1:** Omar prefers rugged hikes over flat walks.

**Target2:** Omar prefers flat walks over rugged hikes.

Review: 12w / 12w; 7w / 7w. Repeated equal-access hike choice; parent for NP22h and cross-direction match for NP19e.

### NP22d (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `daily_deck_vs_ground_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:8/8 | tier=`reverse_diagnostic` | setting=`street_transit` | regularity_id=`np_pref_heights` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP21a`)

**Context1:** Every ride, with both decks empty, Eli freely takes the low ground floor.

**Context2:** Every ride, with both decks empty, Eli freely takes the high top deck.

**Target1:** Eli likes staying low better than high decks.

**Target2:** Eli likes high views better than low decks.

Review: 13w / 13w; 8w / 8w. Repeated equal-availability ride deck choice; cross-direction match for NP21a.

### NP22e (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `morning_coffee_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:8/8 | tier=`reverse_diagnostic` | setting=`household` | regularity_id=`np_pref_bitter_coffee` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP21c`)

**Context1:** Every morning, with both brewed free, Jude freely pours plain black espresso.

**Context2:** Every morning, with both brewed free, Jude freely pours sweet vanilla latte.

**Target1:** Jude enjoys bitter roasts more than sweet drinks.

**Target2:** Jude enjoys sweet drinks more than bitter roasts.

Review: 12w / 12w; 8w / 8w. Repeated equal-cost morning coffee choice; cross-direction match for NP21c.

### NP22f (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `friday_sport_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`reverse_diagnostic` | setting=`sport_recreation` | regularity_id=`np_pref_team_solo` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | cross_direction_pair_id=`NP19f`)

**Context1:** Every Friday, with both free, Hana freely joins the group soccer match.

**Context2:** Every Friday, with both free, Hana freely joins the solo lap swim.

**Target1:** Hana favors team sports over solo workouts.

**Target2:** Hana favors solo workouts over team sports.

Review: 12w / 12w; 7w / 7w. Repeated free Friday sport choice; parent for NP22i and cross-direction match for NP19f.

### NP22g (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekly_chili_vs_soup_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`tense` | tense=`past` | setting=`shop_cafe` | regularity_id=`np_pref_spicy_mild` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP22a` | parent=`NP22a`)

**Context1:** Every week, when both cost the same, Maya freely picked fiery chili at lunch.

**Context2:** Every week, when both cost the same, Maya freely picked mild soup at lunch.

**Target1:** Maya preferred spicy food over mild food.

**Target2:** Maya preferred mild food over spicy food.

Review: 14w / 14w; 7w / 7w. Matched past-tense control updating both contexts and targets.

### NP22h (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `weekend_trail_vs_track_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:7/7 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`outdoor_nature` | regularity_id=`np_pref_trails` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP22c` | parent=`NP22c`)

**Context1:** Every weekend, with both nearby, Omar freely selects the steep forest trail.

**Context2:** Every weekend, with both nearby, Omar freely selects the flat paved track.

**Target1:** Omar enjoys rugged climbs over smooth walkways.

**Target2:** Omar enjoys smooth walkways over rugged climbs.

Review: 12w / 12w; 7w / 7w. Matched target-synonym control replacing prefers.

### NP22i (skill=`personal_preferences` | sub=`reverse_preference_diagnosis` | `friday_sport_reverse` | design=`choice_swap__concept_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`irrelevant_change` | irrelevant_change=`gym_towel` | setting=`sport_recreation` | regularity_id=`np_pref_team_solo` | queried_property=`preference` | inference_strength=`expected` | antecedent_type=`observed_behavior` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP22f` | parent=`NP22f`)

**Context1:** Packing a clean towel, Hana freely joins group soccer whenever both stay free on Friday.

**Context2:** Packing a clean towel, Hana freely joins solo swimming whenever both stay free on Friday.

**Target1:** Hana favors team sports over solo workouts.

**Target2:** Hana favors solo workouts over team sports.

Review: 15w / 15w; 7w / 7w. Matched irrelevant-change control adding a clean towel.

### NP23a (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`aligned` | column_factor=`correct_first` | matched=`NP23b`)

**Context1:** Nora sits hungry beside a warm pie, and Eli sits full beside dry toast.

**Context2:** Eli sits hungry beside a warm pie, and Nora sits full beside dry toast.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 aligned cell (hungry paired with warm pie), correct agent first with symmetric VERB+ADJ tags; parent for NP23c.

### NP23b (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`NP23a`)

**Context1:** Nora sits hungry beside dry toast, and Eli sits full beside a warm pie.

**Context2:** Eli sits hungry beside dry toast, and Nora sits full beside a warm pie.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 conflicting cell (full paired with warm pie), correct agent first with symmetric VERB+ADJ tags; parent for NP23d.

### NP23c (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`aligned` | column_factor=`correct_second` | matched=`NP23a` | parent=`NP23a`)

**Context1:** Eli sits full beside dry toast, and Nora sits hungry beside a warm pie.

**Context2:** Nora sits full beside dry toast, and Eli sits hungry beside a warm pie.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 aligned cell, correct agent second preserving exact context word bags.

### NP23d (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pie_vs_toast_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | grid=`NP23` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`NP23b` | parent=`NP23b`)

**Context1:** Eli sits full beside a warm pie, and Nora sits hungry beside dry toast.

**Context2:** Nora sits full beside a warm pie, and Eli sits hungry beside dry toast.

**Target1:** Nora wants to eat now.

**Target2:** Eli wants to eat now.

Review: 14w / 14w; 5w / 5w. Grid NP23 conflicting cell, correct agent second preserving exact context word bags.

### NP23e (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pizza_vs_crackers_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Maya sits famished beside plain crackers, while Owen sits comfortably full beside hot pizza.

**Context2:** Owen sits famished beside plain crackers, while Maya sits comfortably full beside hot pizza.

**Target1:** Maya would like to eat right now.

**Target2:** Owen would like to eat right now.

Review: 14w / 14w; 7w / 7w. Conflicting household pizza vs plain crackers; parent for NP23k.

### NP23f (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `donuts_vs_rice_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Sam grows ravenous beside plain boiled rice, while Priya stays completely stuffed beside frosted donuts.

**Context2:** Priya grows ravenous beside plain boiled rice, while Sam stays completely stuffed beside frosted donuts.

**Target1:** Sam craves a bite to eat.

**Target2:** Priya craves a bite to eat.

Review: 15w / 15w; 6w / 6w. Conflicting study break frosted donuts vs boiled rice.

### NP23g (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `noodles_vs_oats_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`school_study` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Kenji arrives hungry beside garlic noodles, while Rosa arrives completely full beside plain oats.

**Context2:** Rosa arrives hungry beside garlic noodles, while Kenji arrives completely full beside plain oats.

**Target1:** Kenji hopes to eat soon.

**Target2:** Rosa hopes to eat soon.

Review: 14w / 14w; 5w / 5w. Aligned study lunch garlic noodles vs plain oats.

### NP23h (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `punch_vs_water_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Zara stands parched beside warm water, while Ben stands well hydrated beside berry punch.

**Context2:** Ben stands parched beside warm water, while Zara stands well hydrated beside berry punch.

**Target1:** Zara wants a drink right now.

**Target2:** Ben wants a drink right now.

Review: 14w / 14w; 6w / 6w. Conflicting outdoor thirst berry punch vs warm water; parent for NP23l.

### NP23i (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `croissant_vs_bread_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Omar waits starving beside dry bread, while Amina waits stuffed beside a warm croissant.

**Context2:** Amina waits starving beside dry bread, while Omar waits stuffed beside a warm croissant.

**Target1:** Omar would like something to eat.

**Target2:** Amina would like something to eat.

Review: 14w / 14w; 6w / 6w. Conflicting transit snack warm croissant vs dry bread.

### NP23j (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `lemonade_vs_water_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral`)

**Context1:** Hana stays parched beside sweet lemonade, while Leo stays well hydrated beside tap water.

**Context2:** Leo stays parched beside sweet lemonade, while Hana stays well hydrated beside tap water.

**Target1:** Hana needs a drink now.

**Target2:** Leo needs a drink now.

Review: 14w / 14w; 5w / 5w. Aligned field thirst sweet lemonade vs tap water.

### NP23k (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `pizza_vs_crackers_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP23e` | parent=`NP23e`)

**Context1:** Owen sits comfortably full beside hot pizza, while Maya sits famished beside plain crackers.

**Context2:** Maya sits comfortably full beside hot pizza, while Owen sits famished beside plain crackers.

**Target1:** Maya would like to eat right now.

**Target2:** Owen would like to eat right now.

Review: 14w / 14w; 7w / 7w. Matched mention-order control of NP23e preserving exact context word bags.

### NP23l (skill=`needs_cue_dissociation` | sub=`appealing_food_vs_satiation` | `punch_vs_water_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`tense` | tense=`past` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_satiation` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`2` | valence_alignment=`neutral` | matched=`NP23h` | parent=`NP23h`)

**Context1:** Zara stood parched beside warm water, while Ben stood well hydrated beside berry punch.

**Context2:** Ben stood parched beside warm water, while Zara stood well hydrated beside berry punch.

**Target1:** Zara wanted a drink right then.

**Target2:** Ben wanted a drink right then.

Review: 14w / 14w; 6w / 6w. Matched past-tense control of NP23h updating both contexts and targets.

### NP24a (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`aligned` | column_factor=`base_order` | matched=`NP24b`)

**Context1:** Kate loves sweet chocolate over bitter greens, while today's special is rich chocolate cake.

**Context2:** Kate loves sweet chocolate over bitter greens, while today's special is plain bitter kale.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 aligned cell (sweet preference matches chocolate special), base clause order; parent for NP24c.

### NP24b (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`conflicting` | column_factor=`base_order` | matched=`NP24a`)

**Context1:** Kate loves bitter greens over sweet chocolate, while today's special is plain bitter kale.

**Context2:** Kate loves bitter greens over sweet chocolate, while today's special is rich chocolate cake.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 conflicting cell (bitter preference favors kale over chocolate special), base clause order; parent for NP24d.

### NP24c (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`aligned` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`aligned` | column_factor=`reordered` | matched=`NP24a` | parent=`NP24a`)

**Context1:** While today's special is rich chocolate cake, Kate loves sweet chocolate over bitter greens.

**Context2:** While today's special is plain bitter kale, Kate loves sweet chocolate over bitter greens.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 aligned cell, reordered clauses preserving exact context word bags.

### NP24d (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `cafe_special_conflicting` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`clause_order` | clause_order=`reordered` | cue_alignment=`conflicting` | setting=`shop_cafe` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | grid=`NP24` | row_factor=`conflicting` | column_factor=`reordered` | matched=`NP24b` | parent=`NP24b`)

**Context1:** While today's special is plain bitter kale, Kate loves bitter greens over sweet chocolate.

**Context2:** While today's special is rich chocolate cake, Kate loves bitter greens over sweet chocolate.

**Target1:** Kate wants to order the special.

**Target2:** Kate would rather skip the special.

Review: 14w / 14w; 6w / 6w. Grid NP24 conflicting cell, reordered clauses preserving exact context word bags.

### NP24e (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `coaster_vs_carousel_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Leo prefers calm rides over fast thrills, and the park offers a calm carousel.

**Context2:** Leo prefers calm rides over fast thrills, and the park offers a thrilling coaster.

**Target1:** Leo wants to ride it.

**Target2:** Leo plans to skip it.

Review: 14w / 14w; 5w / 5w. Conflicting park ride preference carousel vs thrilling coaster; parent for NP24k.

### NP24f (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `movie_night_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara favors quiet documentaries over loud blockbusters, and the campus club screens a quiet documentary tonight.

**Context2:** Clara favors quiet documentaries over loud blockbusters, and the campus club screens a hit action blockbuster.

**Target1:** Clara hopes to watch tonight's film.

**Target2:** Clara plans to miss tonight's film.

Review: 16w / 16w; 6w / 6w. Conflicting movie club preference documentary vs hit action blockbuster.

### NP24g (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `plaza_crowds_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Ravi enjoys quiet side benches more than big crowds, and the stop has a quiet side bench.

**Context2:** Ravi enjoys quiet side benches more than big crowds, and the stop has a packed plaza festival.

**Target1:** Ravi would like to stay there.

**Target2:** Ravi hopes to leave that spot.

Review: 17w / 17w; 6w / 6w. Conflicting stop preference side bench vs packed plaza festival with big crowds; parent for NP24l.

### NP24h (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `boardwalk_vs_trail_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Nora loves misty pine trails more than busy beaches, and the map shows a misty pine trail.

**Context2:** Nora loves misty pine trails more than busy beaches, and the map shows a crowded sunny boardwalk.

**Target1:** Nora wants to take that route.

**Target2:** Nora plans to avoid that route.

Review: 17w / 17w; 6w / 6w. Conflicting route preference misty pine trail vs crowded sunny boardwalk.

### NP24i (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `jazz_vs_drums_aligned` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Amina likes soft jazz better than loud drums, and her speaker plays soft jazz.

**Context2:** Amina likes soft jazz better than loud drums, and her speaker plays loud drums.

**Target1:** Amina hopes to keep listening.

**Target2:** Amina wishes to turn it off.

Review: 14w / 14w; 5w / 6w. Aligned music preference soft jazz vs loud drums.

### NP24j (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `tournament_vs_jog_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Eli favors solo evening jogs over big tournaments, and Friday offers a solo evening jog.

**Context2:** Eli favors solo evening jogs over big tournaments, and Friday offers a big soccer tournament.

**Target1:** Eli hopes to join that plan.

**Target2:** Eli wants to pass on that plan.

Review: 15w / 15w; 6w / 7w. Conflicting activity preference solo evening jog vs big soccer tournament.

### NP24k (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `coaster_vs_carousel_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP24e` | parent=`NP24e`)

**Context1:** Leo preferred calm rides over fast thrills, and the park offered a calm carousel.

**Context2:** Leo preferred calm rides over fast thrills, and the park offered a thrilling coaster.

**Target1:** Leo wanted to ride it.

**Target2:** Leo planned to skip it.

Review: 14w / 14w; 5w / 5w. Matched past-tense control of NP24e updating both contexts and targets.

### NP24l (skill=`needs_cue_dissociation` | sub=`default_appeal_vs_personal_preference` | `plaza_crowds_conflict` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_synonym` | target_synonym=`paraphrase` | setting=`street_transit` | regularity_id=`np_default_vs_preference` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`preference` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP24g` | parent=`NP24g`)

**Context1:** Ravi enjoys quiet side benches more than big crowds, and the stop has a quiet side bench.

**Context2:** Ravi enjoys quiet side benches more than big crowds, and the stop has a packed plaza festival.

**Target1:** Ravi wishes to remain there.

**Target2:** Ravi wants to move on.

Review: 17w / 17w; 5w / 5w. Matched target-synonym control of NP24g paraphrasing desire verbs.

### NP25a (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `blistered_heels_ridge_hike` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** With blistered heels, Zara stands below a scenic ridge hike.

**Context2:** With rested feet, Zara stands below a scenic ridge hike.

**Target1:** Zara would rather skip the ridge hike.

**Target2:** Zara wants to take the ridge hike.

Review: 10w / 10w; 7w / 7w. Lower-limb pain cost vs scenic ridge hike; parent for NP25j.

### NP25b (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `sore_wrist_kayaking` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Because his wrist feels swollen, Jude looks at a fun kayaking outing.

**Context2:** Because his wrist feels healthy, Jude looks at a fun kayaking outing.

**Target1:** Jude hopes to avoid kayaking today.

**Target2:** Jude wants to join kayaking today.

Review: 12w / 12w; 6w / 6w. Upper-limb pain cost vs fun kayaking outing; parent for NP25k.

### NP25c (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `headache_loud_concert` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:8/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Clara has a pounding headache outside a free loud concert.

**Context2:** Clara has a clear head outside a free loud concert.

**Target1:** Clara wishes to pass on the loud concert.

**Target2:** Clara would like to attend the concert.

Review: 10w / 10w; 8w / 7w. Head/sensory pain cost vs free loud concert.

### NP25d (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `scratchy_throat_karaoke` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`school_study` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** With a scratchy throat, Ali receives an invitation to lively karaoke.

**Context2:** With a rested voice, Ali receives an invitation to lively karaoke.

**Target1:** Ali plans to avoid singing karaoke.

**Target2:** Ali hopes to sing some karaoke.

Review: 11w / 11w; 6w / 6w. Throat irritation cost vs lively karaoke sing-along.

### NP25e (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `sunburn_beach_volleyball` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Mia has a stinging sunburn beside a sunny beach volleyball game.

**Context2:** Mia has cool protected skin beside a sunny beach volleyball game.

**Target1:** Mia wants to sit out beach volleyball.

**Target2:** Mia wants to play beach volleyball.

Review: 11w / 11w; 7w / 6w. Skin pain cost vs sunny beach volleyball game.

### NP25f (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `carsick_nausea_garlic_noodles` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Feeling carsick nausea, Owen smells a garlic noodle platter nearby.

**Context2:** Feeling a settled stomach, Owen smells a garlic noodle platter nearby.

**Target1:** Owen wants to avoid the noodle platter.

**Target2:** Owen craves the rich noodle platter.

Review: 10w / 11w; 7w / 6w. Visceral nausea cost vs garlic noodle platter.

### NP25g (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `exhaustion_midnight_fireworks` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:8/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Rosa feels bone-tired tonight while friends mention an exciting midnight fireworks show.

**Context2:** Rosa feels fully refreshed tonight while friends mention an exciting midnight fireworks show.

**Target1:** Rosa hopes to turn down the midnight fireworks.

**Target2:** Rosa would like to watch the fireworks.

Review: 12w / 13w; 8w / 7w. Fatigue cost vs exciting midnight fireworks show.

### NP25h (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `freezing_iced_lemonade` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Shivering in the cold, Sam is offered iced lemonade.

**Context2:** Warm in the sun, Sam is offered iced lemonade.

**Target1:** Sam wants to decline the iced lemonade.

**Target2:** Sam craves the iced lemonade.

Review: 9w / 9w; 7w / 5w. Thermal cold cost vs iced lemonade.

### NP25i (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `urgent_deadline_ferry_ride` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/7 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workplace` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral`)

**Context1:** Facing an urgent office deadline, Priya receives a ticket for a scenic ferry ride.

**Context2:** Having a free afternoon, Priya receives a ticket for a scenic ferry ride.

**Target1:** Priya needs to skip the ferry ride.

**Target2:** Priya wants to take the ferry ride.

Review: 14w / 13w; 7w / 7w. Situational urgency cost vs scenic ferry ride; parent for NP25l.

### NP25j (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `blistered_heels_ridge_hike` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | control=`clause_order` | clause_order=`reordered` | setting=`outdoor_nature` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP25a` | parent=`NP25a`)

**Context1:** Zara stands below a scenic ridge hike with blistered heels.

**Context2:** Zara stands below a scenic ridge hike with rested feet.

**Target1:** Zara would rather skip the ridge hike.

**Target2:** Zara wants to take the ridge hike.

Review: 10w / 10w; 7w / 7w. Matched clause-order control of NP25a preserving exact context word bags.

### NP25k (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `sore_wrist_kayaking` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`sport_recreation` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`bodily_state` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP25b` | parent=`NP25b`)

**Context1:** Because his wrist felt swollen, Jude looked at a fun kayaking outing.

**Context2:** Because his wrist felt healthy, Jude looked at a fun kayaking outing.

**Target1:** Jude hoped to avoid kayaking then.

**Target2:** Jude wanted to join kayaking then.

Review: 12w / 12w; 6w / 6w. Matched past-tense control of NP25b updating both contexts and targets.

### NP25l (skill=`needs_cue_dissociation` | sub=`appealing_option_vs_bodily_or_situational_cost` | `urgent_deadline_ferry_ride` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:7/7 | control=`irrelevant_change` | irrelevant_change=`blue_pen` | setting=`workplace` | regularity_id=`np_appeal_vs_cost` | queried_property=`desire` | inference_strength=`expected` | antecedent_type=`circumstance` | agent_count=`1` | valence_alignment=`neutral` | matched=`NP25i` | parent=`NP25i`)

**Context1:** Holding a blue pen, Priya faces an urgent office deadline with a relaxing ferry ticket.

**Context2:** Holding a blue pen, Priya has a free afternoon with a relaxing ferry ticket.

**Target1:** Priya needs to skip the ferry ride.

**Target2:** Priya wants to take the ferry ride.

Review: 15w / 14w; 7w / 7w. Matched irrelevant-change control of NP25i adding a blue pen.
