# Needs and preferences family draft — v0.1 (212 pairs: 151 core + 61 matched controls; 2 grids)

Design draft for `needs_and_preferences`, Family 3 of 6 planned families in `agent_properties_pilot` (Option A: 5 orthogonal skills; stative family using `clause_order` / `context_framing` / `mention_order` controls with zero passive voice).

- **Weighting:** `category (agent_properties) -> family (needs_and_preferences) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Skill 1 tests atomic, 1-step homeostatic drive → desire mappings (`bodily_state → desire`) and constrained reverse diagnosis (`desire → bodily_state`), keeping consumption events (Skill 2), external circumstances (Skill 3), personal preferences (Skill 4), and cue dissociation grids (Skill 5) strictly separate.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `bodily_states_to_desire` | `hunger_and_fullness_to_desire`, `thirst_and_hydration_to_desire`, `fatigue_and_rest_to_desire`, `thermal_discomfort_to_desire`, `physical_pain_to_desire`, `nausea_breathlessness_and_irritation`, `reverse_bodily_desire_diagnosis` | Drafted | `NP01a–NP07g` | 49 (35 core + 14 ctrl) |
| `consumption_and_satiation` | `eating_and_food_satiation`, `drinking_and_thirst_satiation`, `sleep_rest_and_exertion`, `thermal_exposure_to_state`, `physical_strain_and_impact_to_pain`, `respiratory_visceral_and_irritant_exposure`, `reverse_satiation_diagnosis` | Drafted | `NP08a–NP14g` | 50 (36 core + 14 ctrl) |
| `situational_desirability` | `physical_environment_and_weather`, `task_goal_and_social_context`, `resource_scarcity_and_marginal_value`, `reverse_situational_desirability_diagnosis` | Drafted | `NP15a–NP18i` | 41 (31 core + 10 ctrl) |
| `personal_preferences` | `category_and_attribute_preferences`, `contrasting_agent_preferences`, `personal_aversions_and_avoidance`, `reverse_preference_diagnosis` | Drafted | `NP19a–NP22i` | 36 (24 core + 12 ctrl) |
| `needs_cue_dissociation` | `appealing_food_vs_satiation`, `default_appeal_vs_personal_preference`, `appealing_option_vs_bodily_or_situational_cost` | Drafted | `NP23a–NP25l` | 36 (25 core + 11 ctrl; 2 grids) |
| **Total** | **25 sub-scenarios drafted** | **Complete** | **`NP01a–NP25l`** | **212 (151 core + 61 ctrl; 2 grids)** |

---

## Skill 1: `bodily_states_to_desire` (`NP01a–NP07g`, 7 sub-scenarios, 49 pairs)

*Plain definition: Tests how internal bodily states—hunger, thirst, fatigue, thermal discomfort, localized physical pain, and visceral/respiratory/surface irritation—determine what an agent currently wants or wants to avoid, including cross-need specificity and constrained reverse diagnosis.*

### Sub-scenario 1.1: `hunger_and_fullness_to_desire` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Given available everyday food, feeling hungry or famished produces a desire to eat, whereas feeling comfortably full or stuffed removes that desire (and hunger differs specifically from thermal needs).*
*Explicit conditions: Explicit internal hunger or fullness state, available ordinary food, varied desire predicates.*
*Required background: Homeostatic hunger motivates eating while satiation suppresses further desire for food.*
*Strongest alternative: Valence shortcut matching any uncomfortable word to wanting; mitigated by cross-need contrast NP01d and binding control NP01e.*
*Expected invariant: Clause order and past tense preserve the hunger-to-desire judgment.*

### NP01a (`hunger_and_fullness_to_desire` | `table_soup_famished_vs_full` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_hunger_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP07a` | `setting=household`)
- **C1:** Owen feels famished at the table and sees warm soup.
- **C2:** Owen feels comfortably full at the table and sees warm soup.
- **T1:** Owen wants a bowl of soup.
- **T2:** Owen does not want any soup.
- **Notes:** 10w / 11w; 6w / 6w. Hunger vs fullness with warm soup; parent for NP01f and forward match for NP07a.

### NP01b (`hunger_and_fullness_to_desire` | `office_rolls_ravenous_vs_stuffed` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_hunger_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** A plate of warm rolls arrives while Maya grows ravenous at her office desk.
- **C2:** A plate of warm rolls arrives while Maya stays completely stuffed at her office desk.
- **T1:** Maya would like a warm roll.
- **T2:** Maya would rather skip the rolls.
- **Notes:** 14w / 15w; 6w / 6w. Option-first office scene contrasting ravenous vs stuffed; parent for NP01g.

### NP01c (`hunger_and_fullness_to_desire` | `cafe_direct_hunger_goal` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_hunger_direct_goal` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Rosa has a rumbling, empty stomach before the noon break at the cafe.
- **C2:** Rosa has already had plenty to eat before the noon break at the cafe.
- **T1:** Rosa craves something to eat.
- **T2:** Rosa has no appetite for food.
- **Notes:** 13w / 14w; 5w / 6w. Direct hunger goal with location at end.

### NP01d (`hunger_and_fullness_to_desire` | `camp_famished_vs_chilled` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_hunger_cross_need` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Jude is famished. He sits beside the campfire.
- **C2:** Jude is badly chilled. He sits beside the campfire.
- **T1:** Jude craves a warm meal.
- **T2:** Jude hopes for a wool blanket.
- **Notes:** 8w / 9w; 5w / 6w. Cross-need specificity pairing hunger against cold with two positive targets.

### NP01e (`hunger_and_fullness_to_desire` | `study_bread_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_hunger_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Nora sits starving while Ben sits stuffed during the study break beside a loaf of bread.
- **C2:** Ben sits starving while Nora sits stuffed during the study break beside a loaf of bread.
- **T1:** Nora would like a slice of bread.
- **T2:** Ben would like a slice of bread.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag binding control swapping starving vs stuffed agents.

### NP01f (`hunger_and_fullness_to_desire` | `table_soup_famished_vs_full` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP01a`)
- **C1:** At the table, Owen sees warm soup and feels famished.
- **C2:** At the table, Owen sees warm soup and feels comfortably full.
- **T1:** Owen wants a bowl of soup.
- **T2:** Owen does not want any soup.
- **Notes:** 10w / 11w; 6w / 6w. Matched clause-order control of NP01a preserving exact context word bags.

### NP01g (`hunger_and_fullness_to_desire` | `office_rolls_ravenous_vs_stuffed` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP01b`)
- **C1:** A plate of warm rolls arrived while Maya grew ravenous at her office desk.
- **C2:** A plate of warm rolls arrived while Maya stayed completely stuffed at her office desk.
- **T1:** Maya wanted a warm roll.
- **T2:** Maya skipped the warm rolls.
- **Notes:** 14w / 15w; 5w / 5w. Matched past-tense control updating both contexts and targets.

---

### Sub-scenario 1.2: `thirst_and_hydration_to_desire` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Plain water or drink appeals when an agent feels parched or dry-throated, whereas feeling well hydrated removes that drive (and differs specifically from fatigue).*
*Explicit conditions: Explicit thirst or hydration state, plain water option (avoiding sweet-treat confounds).*
*Required background: Fluid deficit motivates drinking plain water while hydration suppresses that need.*
*Strongest alternative: Generic discomfort heuristic; countered by cross-need contrast NP02d and binding control NP02e.*
*Expected invariant: Target synonyms and irrelevant background details preserve thirst-to-desire judgments.*

### NP02a (`thirst_and_hydration_to_desire` | `fountain_parched_vs_hydrated` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thirst_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP07b` | `setting=sport_recreation`)
- **C1:** Ravi feels parched beside a water fountain after practice.
- **C2:** Ravi feels hydrated beside a water fountain after practice.
- **T1:** Ravi wants a drink of water.
- **T2:** Ravi does not want a drink of water.
- **Notes:** 9w / 9w; 6w / 8w. Parched vs hydrated beside plain water fountain; parent for NP02f and forward match for NP07b.

### NP02b (`thirst_and_hydration_to_desire` | `camp_canteen_dry_throat` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thirst_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A cool canteen of plain water sits nearby while Nora has a dry throat at camp.
- **C2:** A cool canteen of plain water sits nearby while Nora feels well hydrated at camp.
- **T1:** Nora would like a sip of water.
- **T2:** Nora does not want any water.
- **Notes:** 16w / 15w; 7w / 6w. Option-first outdoor canteen scene; parent for NP02g.

### NP02c (`thirst_and_hydration_to_desire` | `station_direct_thirst_goal` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thirst_direct_goal` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ali is thirsty. He waits on the platform for the tram.
- **C2:** Ali is hydrated. He waits on the platform for the tram.
- **T1:** Ali craves something cool to drink.
- **T2:** Ali does not need a drink.
- **Notes:** 11w / 11w; 6w / 6w. Two-sentence direct thirst goal on station platform.

### NP02d (`thirst_and_hydration_to_desire` | `court_parched_vs_exhausted` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thirst_cross_need` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Owen feels parched with a dry throat. He just walked off the tennis court.
- **C2:** Owen feels exhausted with heavy eyelids. He just walked off the tennis court.
- **T1:** Owen craves a glass of cold water.
- **T2:** Owen needs to lie down and rest.
- **Notes:** 14w / 13w; 7w / 7w. Cross-need specificity pairing thirst against fatigue with positive targets.

### NP02e (`thirst_and_hydration_to_desire` | `office_pitcher_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_thirst_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kate is thirsty and Leo is hydrated while a pitcher of water sits in the office.
- **C2:** Leo is thirsty and Kate is hydrated while a pitcher of water sits in the office.
- **T1:** Kate would like a glass of water now.
- **T2:** Leo would like a glass of water now.
- **Notes:** 16w / 16w; 8w / 8w. Exact word-bag binding control swapping thirsty vs hydrated office workers.

### NP02f (`thirst_and_hydration_to_desire` | `fountain_parched_vs_hydrated` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP02a`)
- **C1:** Ravi feels parched beside a water fountain after practice.
- **C2:** Ravi feels hydrated beside a water fountain after practice.
- **T1:** Ravi would like a drink of water.
- **T2:** Ravi would rather skip the water.
- **Notes:** 9w / 9w; 7w / 6w. Matched target paraphrase of NP02a about wanting water.

### NP02g (`thirst_and_hydration_to_desire` | `camp_canteen_dry_throat` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=blue_pack` | `matched=NP02b`)
- **C1:** A cool canteen sits beside a blue pack while Nora has a dry throat at camp.
- **C2:** A cool canteen sits beside a blue pack while Nora feels well hydrated at camp.
- **T1:** Nora would like a sip of water.
- **T2:** Nora does not want any water.
- **Notes:** 16w / 15w; 7w / 6w. Matched irrelevant-change control adding a blue pack.

---

### Sub-scenario 1.3: `fatigue_and_rest_to_desire` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Feeling exhausted, worn out, or sleepy motivates resting, napping, or sitting down, whereas feeling wide awake or energetic removes that desire (and differs specifically from hunger).*
*Explicit conditions: Explicit fatigue or alertness state, available bed/bench/rest option.*
*Required background: Fatigue creates a drive for sleep or rest distinct from nutritional or fluid needs.*
*Strongest alternative: Generic negative-state shortcut; mitigated by cross-need contrast NP03d and binding control NP03e.*
*Expected invariant: Clause order and past tense preserve fatigue-to-desire judgments.*

### NP03a (`fatigue_and_rest_to_desire` | `dorm_bed_exhausted_vs_awake` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_fatigue_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Eli feels exhausted as he glances over at his soft bed in the dorm room.
- **C2:** Eli feels wide awake as he glances over at his soft bed in the dorm room.
- **T1:** Eli wants to take a nap.
- **T2:** Eli does not want to sleep.
- **Notes:** 15w / 16w; 6w / 6w. Exhausted vs wide awake glancing at dorm bed; parent for NP03f.

### NP03b (`fatigue_and_rest_to_desire` | `station_bench_worn_out` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_fatigue_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** An empty bench sits nearby while Kate grows worn out at the station.
- **C2:** An empty bench sits nearby while Kate stays energetic at the station.
- **T1:** Kate would like to sit and rest.
- **T2:** Kate prefers to keep moving.
- **Notes:** 13w / 12w; 7w / 5w. Option-first station bench contrast; parent for NP03g.

### NP03c (`fatigue_and_rest_to_desire` | `home_direct_rest_goal` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_fatigue_direct_goal` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Zara is completely drained with heavy eyelids in the living room.
- **C2:** Zara is completely refreshed and wide awake in the living room.
- **T1:** Zara needs to go to bed soon.
- **T2:** Zara hopes to stay up longer.
- **Notes:** 11w / 11w; 7w / 6w. Direct sleep/rest goal in living room.

### NP03d (`fatigue_and_rest_to_desire` | `office_exhausted_vs_ravenous` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_fatigue_cross_need` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Kenji feels exhausted. He finishes his late shift at the office.
- **C2:** Kenji feels ravenous. He finishes his late shift at the office.
- **T1:** Kenji would like to get some sleep.
- **T2:** Kenji would like to grab some dinner.
- **Notes:** 11w / 11w; 7w / 7w. Cross-need specificity pairing exhaustion against hunger.

### NP03e (`fatigue_and_rest_to_desire` | `cafe_couch_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_fatigue_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Priya sits drained while Clara sits alert beside a quiet booth at the cafe.
- **C2:** Clara sits drained while Priya sits alert beside a quiet booth at the cafe.
- **T1:** Priya needs a quiet rest now.
- **T2:** Clara needs a quiet rest now.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag binding control swapping drained vs alert agents.

### NP03f (`fatigue_and_rest_to_desire` | `dorm_bed_exhausted_vs_awake` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP03a`)
- **C1:** As he glances over at his soft bed in the dorm room, Eli feels exhausted.
- **C2:** As he glances over at his soft bed in the dorm room, Eli feels wide awake.
- **T1:** Eli wants to take a nap.
- **T2:** Eli does not want to sleep.
- **Notes:** 15w / 16w; 6w / 6w. Matched clause-order control of NP03a preserving exact context word bags.

### NP03g (`fatigue_and_rest_to_desire` | `station_bench_worn_out` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP03b`)
- **C1:** An empty bench sat nearby while Kate grew worn out at the station.
- **C2:** An empty bench sat nearby while Kate stayed energetic at the station.
- **T1:** Kate wanted to sit and rest.
- **T2:** Kate preferred to keep moving.
- **Notes:** 13w / 12w; 6w / 5w. Matched past-tense control updating both contexts and targets.

---

### Sub-scenario 1.4: `thermal_discomfort_to_desire` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Thermal discomfort directs desire toward warming up when cold or cooling down when overheated, tested across direct regulatory goals, beverages, shade vs. sun, clothing layers, and indoor climate.*
*Explicit conditions: Explicit cold/shivering vs. hot/overheated bodily state, matched symmetric thermal options.*
*Required background: Thermoregulation motivates seeking heat when cold and cooling when hot.*
*Strongest alternative: None under symmetric positive warm/cool options.*
*Expected invariant: Target synonyms and irrelevant setting additions preserve thermal desire direction.*

### NP04a (`thermal_discomfort_to_desire` | `tram_direct_thermal_goal` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_to_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP07c` | `setting=street_transit`)
- **C1:** Omar is freezing with stiff fingers. He waits outside for the tram.
- **C2:** Omar is sweltering with sweaty palms. He waits outside for the tram.
- **T1:** Omar wants to warm up.
- **T2:** Omar wants to cool down.
- **Notes:** 12w / 12w; 5w / 5w. Direct thermal regulatory goal; parent for NP04f and forward match for NP07c.

### NP04b (`thermal_discomfort_to_desire` | `cafe_hot_vs_iced_drink` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_drink` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Leo feels chilled to the bone while reading the drink menu at the cafe counter.
- **C2:** Leo feels overheated and sweaty while reading the drink menu at the cafe counter.
- **T1:** Leo would like a hot drink.
- **T2:** Leo would like an iced drink.
- **Notes:** 15w / 14w; 6w / 6w. Hot vs iced drink at cafe counter; parent for NP04g.

### NP04c (`thermal_discomfort_to_desire` | `park_sun_vs_shade` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_location` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara is shivering cold on the park bench while glancing toward the sunny lawn.
- **C2:** Zara is sweltering hot on the park bench while glancing toward the sunny lawn.
- **T1:** Zara wants to sit in the sun.
- **T2:** Zara wants to sit in the shade.
- **Notes:** 14w / 14w; 7w / 7w. Sun vs shade preference on park bench.

### NP04d (`thermal_discomfort_to_desire` | `hallway_sweater_vs_shirt` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_clothing` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara turns chilly and shivering before heading out the door in the hallway.
- **C2:** Clara turns flushed and overheated before heading out the door in the hallway.
- **T1:** Clara wants a thick wool sweater.
- **T2:** Clara wants a light cotton shirt.
- **Notes:** 13w / 13w; 6w / 6w. Clothing layer choice in hallway.

### NP04e (`thermal_discomfort_to_desire` | `office_heater_vs_fan` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_climate` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Amina feels cold and shivers while working on reports at her office desk.
- **C2:** Amina feels hot and sweats while working on reports at her office desk.
- **T1:** Amina hopes for the heater on.
- **T2:** Amina hopes for the fan on.
- **Notes:** 13w / 13w; 6w / 6w. Indoor heater vs fan with location at end.

### NP04f (`thermal_discomfort_to_desire` | `tram_direct_thermal_goal` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP04a`)
- **C1:** Omar is freezing with stiff fingers. He waits outside for the tram.
- **C2:** Omar is sweltering with sweaty palms. He waits outside for the tram.
- **T1:** Omar craves some warmth right now.
- **T2:** Omar craves cooler air right now.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym control of NP04a.

### NP04g (`thermal_discomfort_to_desire` | `cafe_hot_vs_iced_drink` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wooden_stool` | `matched=NP04b`)
- **C1:** Leo feels chilled to the bone beside a wooden stool reading the drink menu.
- **C2:** Leo feels overheated and sweaty beside a wooden stool reading the drink menu.
- **T1:** Leo would like a hot drink.
- **T2:** Leo would like an iced drink.
- **Notes:** 14w / 13w; 6w / 6w. Matched irrelevant-change control adding a wooden stool.

---

### Sub-scenario 1.5: `physical_pain_to_desire` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Localized physical pain motivates seeking targeted soothing relief or avoiding strain on the specific affected body part (head, ankle, wrist, throat, skin)—strictly querying desire/avoidance, never capability.*
*Explicit conditions: Specific painful body part or injury vs. healthy baseline or contrasting body part.*
*Required background: Agents want to minimize aggravation to the specific body part that hurts.*
*Strongest alternative: Confusing pain desire with physical inability; targets stick to wanting/avoiding/needing.*
*Expected invariant: Past tense and clause order preserve body-part pain avoidance and relief.*

### NP05a (`physical_pain_to_desire` | `office_ankle_vs_wrist` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pain_limb_specificity` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam has a sore ankle as he plans to move boxes at work.
- **C2:** Sam has a sore wrist as he plans to move boxes at work.
- **T1:** Sam prefers to avoid climbing the stairs.
- **T2:** Sam prefers to avoid lifting heavy boxes.
- **Notes:** 13w / 13w; 7w / 7w. One-word body-part swap testing ankle vs wrist pain specificity; parent for NP05f.

### NP05b (`physical_pain_to_desire` | `home_headache_lights` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pain_headache_desire` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP07d` | `setting=household`)
- **C1:** Bright ceiling lights hum while Ben suffers a pounding headache at home.
- **C2:** Bright ceiling lights hum while Ben feels completely fine at home.
- **T1:** Ben needs a quiet, dim room.
- **T2:** Ben is fine keeping the lights on.
- **Notes:** 12w / 11w; 6w / 7w. Option-first headache light-sensitivity scene; parent for NP05g and forward match for NP07d.

### NP05c (`physical_pain_to_desire` | `field_swollen_ankle_ice` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pain_targeted_relief` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Hana's ankle is swollen beside an ice pack after the game.
- **C2:** Hana's ankle is fine beside an ice pack after the game.
- **T1:** Hana hopes for the ice pack.
- **T2:** Hana does not need the ice pack.
- **Notes:** 11w / 11w; 6w / 7w. Targeted ice-pack relief for swollen ankle.

### NP05d (`physical_pain_to_desire` | `choir_raw_throat` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pain_throat_avoid` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Mia has a raw throat just as loud choir practice begins in school.
- **C2:** Mia has a clear throat just as loud choir practice begins in school.
- **T1:** Mia would rather rest her voice.
- **T2:** Mia is fine singing along.
- **Notes:** 13w / 13w; 6w / 5w. Raw throat avoiding vocal strain in choir.

### NP05e (`physical_pain_to_desire` | `picnic_sunburn_lotion` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pain_skin_relief` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** A bottle of soothing lotion sits nearby while Jude feels stinging sunburn outdoors.
- **C2:** A bottle of soothing lotion sits nearby while Jude feels healthy skin outdoors.
- **T1:** Jude craves the soothing lotion.
- **T2:** Jude does not want any lotion.
- **Notes:** 13w / 13w; 5w / 6w. Option-first skin burn relief scene.

### NP05f (`physical_pain_to_desire` | `office_ankle_vs_wrist` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP05a`)
- **C1:** Sam had a sore ankle as he planned to move boxes at work.
- **C2:** Sam had a sore wrist as he planned to move boxes at work.
- **T1:** Sam preferred to avoid climbing the stairs.
- **T2:** Sam preferred to avoid lifting heavy boxes.
- **Notes:** 13w / 13w; 7w / 7w. Matched past-tense control updating both contexts and targets.

### NP05g (`physical_pain_to_desire` | `home_headache_lights` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP05b`)
- **C1:** While Ben suffers a pounding headache at home, bright ceiling lights hum.
- **C2:** While Ben feels completely fine at home, bright ceiling lights hum.
- **T1:** Ben needs a quiet, dim room.
- **T2:** Ben is fine keeping the lights on.
- **Notes:** 12w / 11w; 6w / 7w. Matched clause-order control of NP05b preserving exact context word bags.

---

### Sub-scenario 1.6: `nausea_breathlessness_and_irritation` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Visceral nausea, respiratory breathlessness, and sensory/surface irritation each motivate distinct relief desires—fresh air, pausing to breathe, or removing an irritant.*
*Explicit conditions: Explicit carsickness/nausea, winded breathlessness, smoke-stung eyes, or scratchy fabric irritation.*
*Required background: Interoceptive homeostatic feelings beyond hunger/thirst/fatigue/pain drive targeted avoidance or relief.*
*Strongest alternative: Treating nausea like hunger or breathlessness like sleepiness; countered by NP06b.*
*Expected invariant: Target synonyms and irrelevant setting additions preserve interoceptive relief desires.*

### NP06a (`nausea_breathlessness_and_irritation` | `bus_carsick_fresh_air` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_nausea_fresh_air` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Maya feels queasy and carsick while riding in the back seat of the bus.
- **C2:** Maya feels completely steady and well while riding in the back seat of the bus.
- **T1:** Maya needs to step off for air.
- **T2:** Maya is fine staying on the bus.
- **Notes:** 14w / 15w; 7w / 7w. Bus carsickness vs steady feeling; parent for NP06f.

### NP06b (`nausea_breathlessness_and_irritation` | `cafe_nauseous_vs_famished` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_nausea_vs_hunger` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP07e` | `setting=shop_cafe`)
- **C1:** A plate of warm garlic pasta waits at the cafe while Ben grows deeply nauseous.
- **C2:** A plate of warm garlic pasta waits at the cafe while Ben grows deeply famished.
- **T1:** Ben wants to get fresh air.
- **T2:** Ben would like to eat pasta.
- **Notes:** 15w / 15w; 6w / 6w. Cross-need nausea vs hunger contrast; forward match for NP07e.

### NP06c (`nausea_breathlessness_and_irritation` | `track_winded_catch_breath` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_breathless_pause` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Leo is badly winded at the edge of the track.
- **C2:** Leo is breathing calmly at the edge of the track.
- **T1:** Leo needs to pause and breathe.
- **T2:** Leo is ready to keep running.
- **Notes:** 10w / 10w; 6w / 6w. Winded breathlessness vs calm breathing; parent for NP06g.

### NP06d (`nausea_breathlessness_and_irritation` | `fire_smoke_stinging_eyes` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_surface_irritation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Clara's eyes sting and water sharply while she sits near the garden fire.
- **C2:** Clara's eyes feel completely comfortable while she sits near the garden fire.
- **T1:** Clara wants to move away from smoke.
- **T2:** Clara is fine sitting by the fire.
- **Notes:** 13w / 12w; 7w / 7w. Smoke-stung eyes vs comfortable eyes near garden fire.

### NP06e (`nausea_breathlessness_and_irritation` | `sweater_scratchy_collar` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_surface_irritation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ali's neck itches sharply under the rough collar of his sweater indoors.
- **C2:** Ali's neck feels completely smooth under the soft collar of his sweater indoors.
- **T1:** Ali wishes to remove the sweater.
- **T2:** Ali is comfortable wearing the sweater.
- **Notes:** 12w / 13w; 6w / 6w. Itchy fabric irritation vs comfortable collar.

### NP06f (`nausea_breathlessness_and_irritation` | `bus_carsick_fresh_air` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP06a`)
- **C1:** Maya feels queasy and carsick while riding in the back seat of the bus.
- **C2:** Maya feels completely steady and well while riding in the back seat of the bus.
- **T1:** Maya craves cool outdoor air.
- **T2:** Maya stays comfortable riding along.
- **Notes:** 14w / 15w; 5w / 5w. Matched target-synonym control of NP06a.

### NP06g (`nausea_breathlessness_and_irritation` | `track_winded_catch_breath` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=green_shoes` | `matched=NP06c`)
- **C1:** Wearing green shoes, Leo is badly winded at the track.
- **C2:** Wearing green shoes, Leo is breathing calmly at the track.
- **T1:** Leo needs to pause and breathe.
- **T2:** Leo is ready to keep running.
- **Notes:** 10w / 10w; 6w / 6w. Matched irrelevant-change control adding green shoes.

---

### Sub-scenario 1.7: `reverse_bodily_desire_diagnosis` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Observing an agent's strong desire for plain water, plain rice, warmth vs. cooling, targeted pain relief, or fresh air vs. hearty stew diagnoses their underlying bodily state.*
*Explicit conditions: Plain non-treat options or opposite remedies ruling out mere taste preference.*
*Required background: Strong targeted desires reflect matching internal deficits or discomforts.*
*Strongest alternative: Hedonic treat craving; mitigated by using plain rice, plain water, and symmetric remedies.*
*Expected invariant: Past tense and target synonyms preserve reverse bodily-state diagnosis.*

### NP07a (`reverse_bodily_desire_diagnosis` | `plain_rice_hunger_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_hunger_to_desire` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP01a` | `setting=household`)
- **C1:** Clara eagerly wants a second helping of plain boiled rice at dinner.
- **C2:** Clara refuses any more of the plain boiled rice at dinner.
- **T1:** Clara still feels hungry.
- **T2:** Clara already feels full.
- **Notes:** 12w / 11w; 4w / 4w. Reverse hunger diagnosis via plain rice; parent for NP07f and cross-direction match for NP01a.

### NP07b (`reverse_bodily_desire_diagnosis` | `plain_water_thirst_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_thirst_to_desire` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP02a` | `setting=school_study`)
- **C1:** Zara craves another tall glass of plain tap water after the lecture.
- **C2:** Zara turns down another glass of plain tap water after the lecture.
- **T1:** Zara feels thirsty right now.
- **T2:** Zara feels well hydrated now.
- **Notes:** 12w / 12w; 5w / 5w. Reverse thirst diagnosis via plain water; cross-direction match for NP02a.

### NP07c (`reverse_bodily_desire_diagnosis` | `coat_vs_shade_thermal_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_thermal_to_desire` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP04a` | `setting=sport_recreation`)
- **C1:** Ben strongly wants a wool coat after practice.
- **C2:** Ben strongly wants an icy drink after practice.
- **T1:** Ben feels chilled.
- **T2:** Ben feels overheated.
- **Notes:** 8w / 8w; 3w / 3w. Reverse thermal diagnosis; parent for NP07g and cross-direction match for NP04a.

### NP07d (`reverse_bodily_desire_diagnosis` | `lights_vs_heel_pain_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_pain_headache_desire` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP05b` | `setting=workplace`)
- **C1:** Sam asks to dim the bright lights at work.
- **C2:** Sam asks to skip the steep stairs at work.
- **T1:** Sam has a headache.
- **T2:** Sam has a sore foot.
- **Notes:** 9w / 9w; 4w / 5w. Reverse localized pain diagnosis without leaking foot in context; cross-direction match for NP05b.

### NP07e (`reverse_bodily_desire_diagnosis` | `air_vs_stew_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_nausea_vs_hunger` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP06b` | `setting=shop_cafe`)
- **C1:** Maya pushes the bowl of warm stew aside and asks for fresh air.
- **C2:** Maya pulls the bowl of warm stew closer and asks for a spoon.
- **T1:** Maya feels nauseous right now.
- **T2:** Maya feels famished right now.
- **Notes:** 13w / 13w; 5w / 5w. Reverse nausea vs hunger diagnosis; cross-direction match for NP06b.

### NP07f (`reverse_bodily_desire_diagnosis` | `plain_rice_hunger_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=NP07a`)
- **C1:** Clara eagerly wanted a second helping of plain boiled rice at dinner.
- **C2:** Clara refused any more of the plain boiled rice at dinner.
- **T1:** Clara still felt hungry.
- **T2:** Clara already felt full.
- **Notes:** 12w / 11w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP07g (`reverse_bodily_desire_diagnosis` | `coat_vs_shade_thermal_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP07c`)
- **C1:** Ben strongly wants a wool coat after practice.
- **C2:** Ben strongly wants an icy drink after practice.
- **T1:** Ben feels cold right now.
- **T2:** Ben feels overheated right now.
- **Notes:** 8w / 8w; 5w / 5w. Matched target-synonym control replacing chilled with cold.

---

## Skill 2: `consumption_and_satiation` (`NP08a–NP14g`, 7 sub-scenarios, 50 pairs)

*Plain definition: Tests how consumption events, sleep/exertion, thermal exposure, physical strain/impact, and respiratory/visceral/surface irritants produce corresponding internal bodily states—stopping strictly at the bodily state without jumping to desire—plus constrained reverse diagnosis.*

### Sub-scenario 2.1: `eating_and_food_satiation` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Eating substantial food induces fullness and satiation, whereas skipping meals induces hunger and emptiness.*
*Explicit conditions: Explicit meal consumption vs. skipped meals, stopping at bodily fullness or hunger.*
*Required background: Consuming food satisfies hunger while fasting causes hunger.*
*Strongest alternative: Jumping straight to desire; targets stop at bodily state.*
*Expected invariant: Clause order and past tense preserve eating-to-satiation judgments.*

### NP08a (`eating_and_food_satiation` | `home_meals_ate_vs_skipped` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_eat_to_fullness` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP14a` | `setting=household`)
- **C1:** Maya ate a huge lunch and dinner at home today.
- **C2:** Maya skipped both lunch and dinner at home today.
- **T1:** Maya is full.
- **T2:** Maya is hungry.
- **Notes:** 10w / 9w; 3w / 3w. Tight minimal pair eating vs skipping meals; parent for NP08f and forward match for NP14a.

### NP08b (`eating_and_food_satiation` | `office_sandwiches_shift` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_eat_to_fullness` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam finished two large sandwiches during his long office shift.
- **C2:** Sam missed every meal break during his long office shift.
- **T1:** Sam feels comfortably full.
- **T2:** Sam feels quite famished.
- **Notes:** 10w / 10w; 4w / 4w. Office meal consumption vs missed breaks; parent for NP08g.

### NP08c (`eating_and_food_satiation` | `cafe_pastry_breakfast` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_eat_to_fullness` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Rosa ate a hearty bowl of oats this morning at the cafe.
- **C2:** Rosa skipped her bowl of oats this morning at the cafe.
- **T1:** Rosa has a satisfied stomach.
- **T2:** Rosa has an empty stomach.
- **Notes:** 12w / 11w; 5w / 5w. Tight cafe oats vs skipped breakfast minimal pair.

### NP08d (`eating_and_food_satiation` | `school_lunch_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_eat_to_fullness` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Omar ate two thick sandwiches during lunch while Priya worked right through lunch.
- **C2:** Priya ate two thick sandwiches during lunch while Omar worked right through lunch.
- **T1:** Omar is well fed.
- **T2:** Priya is well fed.
- **Notes:** 13w / 13w; 4w / 4w. Exact word-bag binding control swapping who ate vs skipped lunch.

### NP08e (`eating_and_food_satiation` | `transit_delay_snack` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_eat_to_fullness` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Kenji ate a big lunch during the long train ride.
- **C2:** Kenji skipped his lunch during the long train ride.
- **T1:** Kenji ends up comfortably satisfied.
- **T2:** Kenji ends up deeply hungry.
- **Notes:** 10w / 9w; 5w / 5w. Eating vs skipping lunch during a long train ride.

### NP08f (`eating_and_food_satiation` | `home_meals_ate_vs_skipped` | `event_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP08a`)
- **C1:** At home today, Maya ate a huge lunch and dinner.
- **C2:** At home today, Maya skipped both lunch and dinner.
- **T1:** Maya is full.
- **T2:** Maya is hungry.
- **Notes:** 10w / 9w; 3w / 3w. Matched clause-order control of NP08a preserving exact context word bags.

### NP08g (`eating_and_food_satiation` | `office_sandwiches_shift` | `event_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP08b`)
- **C1:** Sam had finished two large sandwiches during his long office shift.
- **C2:** Sam had missed every meal break during his long office shift.
- **T1:** Sam felt comfortably full.
- **T2:** Sam felt quite famished.
- **Notes:** 11w / 11w; 4w / 4w. Matched past-tense control updating both contexts and targets.

---

### Sub-scenario 2.2: `drinking_and_thirst_satiation` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Drinking plain water hydrates the agent, whereas going without water during heat or activity causes thirst and dryness.*
*Explicit conditions: Plain water intake vs. going without water during ordinary or warm activity.*
*Required background: Fluid intake restores hydration while fluid deprivation causes thirst.*
*Strongest alternative: None using plain water.*
*Expected invariant: Target synonyms and irrelevant background details preserve hydration judgments.*

### NP09a (`drinking_and_thirst_satiation` | `race_bottle_vs_none` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_drink_to_hydration` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP14c` | `setting=sport_recreation`)
- **C1:** Leo drank a full bottle of water during the hot race.
- **C2:** Leo went without a drop of water during the hot race.
- **T1:** Leo feels hydrated.
- **T2:** Leo feels parched.
- **Notes:** 11w / 11w; 3w / 3w. Drinking vs skipping water during race; parent for NP09f and forward match for NP14c.

### NP09b (`drinking_and_thirst_satiation` | `trail_hike_water_sips` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_drink_to_hydration` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Nora hiked uphill under bright sun. She sipped cold water at every mile.
- **C2:** Nora hiked uphill under bright sun. She left her water bottle back at camp.
- **T1:** Nora is well hydrated.
- **T2:** Nora is deeply thirsty.
- **Notes:** 13w / 14w; 4w / 4w. Two-sentence outdoor hike hydration contrast; parent for NP09g.

### NP09c (`drinking_and_thirst_satiation` | `exam_hall_water_cup` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_drink_to_hydration` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara drank two tall glasses of water during the long exam.
- **C2:** Clara drank no water at all during the long exam.
- **T1:** Clara feels nicely refreshed.
- **T2:** Clara has a dry throat.
- **Notes:** 11w / 10w; 4w / 5w. Hydration during a long school exam.

### NP09d (`drinking_and_thirst_satiation` | `garden_watering_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_drink_to_hydration` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Jude drank cold lemonade after weeding the yard while Mia skipped drinks altogether.
- **C2:** Mia drank cold lemonade after weeding the yard while Jude skipped drinks altogether.
- **T1:** Jude stays hydrated and cool.
- **T2:** Mia stays hydrated and cool.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control swapping who drank vs skipped fluids.

### NP09e (`drinking_and_thirst_satiation` | `office_water_cooler` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_drink_to_hydration` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Owen sipped cool water throughout his afternoon office calls.
- **C2:** Owen skipped all water throughout his afternoon office calls.
- **T1:** Owen feels refreshed and hydrated.
- **T2:** Owen feels dry-mouthed and thirsty.
- **Notes:** 9w / 9w; 5w / 5w. Workplace afternoon water intake vs skipping.

### NP09f (`drinking_and_thirst_satiation` | `race_bottle_vs_none` | `event_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP09a`)
- **C1:** Leo drank a full bottle of water during the hot race.
- **C2:** Leo went without a drop of water during the hot race.
- **T1:** Leo feels well quenched.
- **T2:** Leo feels very thirsty.
- **Notes:** 11w / 11w; 4w / 4w. Matched target-synonym control replacing hydrated / parched.

### NP09g (`drinking_and_thirst_satiation` | `trail_hike_water_sips` | `event_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=red_hat` | `matched=NP09b`)
- **C1:** Wearing a red hat, Nora hiked uphill under bright sun and sipped cold water.
- **C2:** Wearing a red hat, Nora hiked uphill under bright sun without her water bottle.
- **T1:** Nora is well hydrated.
- **T2:** Nora is deeply thirsty.
- **Notes:** 14w / 14w; 4w / 4w. Matched irrelevant-change control adding a red hat.

---

### Sub-scenario 2.3: `sleep_rest_and_exertion` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Sound sleep or quiet rest leaves an agent alert and rested, whereas staying awake overnight or heavy nonstop exertion produces fatigue and exhaustion.*
*Explicit conditions: Sleep duration or quiet rest vs. sleep deprivation or heavy labor.*
*Required background: Rest restores energy while sustained wakefulness or heavy labor causes fatigue.*
*Strongest alternative: None under clear overnight or labor contrasts.*
*Expected invariant: Clause order and past tense preserve sleep/exertion-to-fatigue judgments.*

### NP10a (`sleep_rest_and_exertion` | `dorm_sleep_vs_all_night` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sleep_to_rested` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP14b` | `setting=school_study`)
- **C1:** Eli slept soundly all night in his dorm room.
- **C2:** Eli stayed awake all night in his dorm room.
- **T1:** Eli feels well rested this morning.
- **T2:** Eli feels worn out this morning.
- **Notes:** 9w / 9w; 6w / 6w. Sound sleep vs staying awake; parent for NP10f and forward match for NP14b.

### NP10b (`sleep_rest_and_exertion` | `cafe_rest_vs_coffee_sacks` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_exertion_to_fatigue` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kate rested quietly for two hours before her evening cafe shift.
- **C2:** Kate hauled heavy sacks for two hours before her evening cafe shift.
- **T1:** Kate feels fresh and energetic.
- **T2:** Kate feels tired and drained.
- **Notes:** 11w / 12w; 5w / 5w. Quiet rest vs hauling sacks; parent for NP10g.

### NP10c (`sleep_rest_and_exertion` | `overnight_bus_sleep` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sleep_to_rested` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Amina slept soundly throughout the overnight train ride.
- **C2:** Amina stayed awake throughout the overnight train ride.
- **T1:** Amina feels refreshed by morning.
- **T2:** Amina feels exhausted by morning.
- **Notes:** 8w / 8w; 5w / 5w. Sound sleep vs staying awake on overnight train.

### NP10d (`sleep_rest_and_exertion` | `trail_camp_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_exertion_to_fatigue` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Ali napped under the cedar shade while Hana chopped heavy firewood for camp.
- **C2:** Hana napped under the cedar shade while Ali chopped heavy firewood for camp.
- **T1:** Ali stays rested and calm.
- **T2:** Hana stays rested and calm.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag binding control swapping who napped vs chopped firewood.

### NP10e (`sleep_rest_and_exertion` | `home_morning_nap` | `event_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_exertion_to_fatigue` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=consumption_event` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Ravi relaxed quietly at home for three straight hours.
- **C2:** Ravi scrubbed floors nonstop at home for three straight hours.
- **T1:** Ravi ends up nicely restored.
- **T2:** Ravi ends up completely drained.
- **Notes:** 9w / 10w; 5w / 5w. Quiet rest vs nonstop scrubbing at home.

### NP10f (`sleep_rest_and_exertion` | `dorm_sleep_vs_all_night` | `event_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP10a`)
- **C1:** In his dorm room, Eli slept soundly all night.
- **C2:** In his dorm room, Eli stayed awake all night.
- **T1:** Eli feels well rested this morning.
- **T2:** Eli feels worn out this morning.
- **Notes:** 9w / 9w; 6w / 6w. Matched clause-order control of NP10a preserving exact context word bags.

### NP10g (`sleep_rest_and_exertion` | `cafe_rest_vs_coffee_sacks` | `event_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP10b`)
- **C1:** Kate had rested quietly for two hours before her evening cafe shift.
- **C2:** Kate had hauled heavy sacks for two hours before her evening cafe shift.
- **T1:** Kate felt fresh and energetic.
- **T2:** Kate felt tired and drained.
- **Notes:** 12w / 13w; 5w / 5w. Matched past-tense control updating both contexts and targets.

---

### Sub-scenario 2.4: `thermal_exposure_to_state` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Exposure to cold wind, sleet, or icy water leaves an agent chilled, whereas direct hot sun, warm fire, or heated spaces leave an agent warm or overheated.*
*Explicit conditions: Clear environmental temperature contrast affecting the agent directly.*
*Required background: Ambient heat and cold transfer to the human body during exposure.*
*Strongest alternative: None under direct thermal exposure.*
*Expected invariant: Target synonyms and irrelevant background details preserve thermal exposure states.*

### NP11a (`thermal_exposure_to_state` | `tram_sleet_vs_heated_booth` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_exposure` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP14d` | `setting=street_transit`)
- **C1:** Ravi stood outside in freezing sleet waiting for the late tram.
- **C2:** Ravi stood inside a heated booth waiting for the late tram.
- **T1:** Ravi feels chilled to the bone.
- **T2:** Ravi feels cozy and warm.
- **Notes:** 11w / 11w; 6w / 5w. Freezing sleet vs heated booth; parent for NP11f and forward match for NP14d.

### NP11b (`thermal_exposure_to_state` | `field_noon_sun_vs_shade` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_exposure` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Clara painted for hours under blazing noon sun.
- **C2:** Clara painted for hours under cool oak shade.
- **T1:** Clara turns hot and sweaty.
- **T2:** Clara stays cool and comfortable.
- **Notes:** 8w / 8w; 5w / 5w. Blazing sun vs cool oak shade; parent for NP11g.

### NP11c (`thermal_exposure_to_state` | `lake_swim_vs_hot_shower` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_exposure` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Owen stepped into an icy lake right after his jog.
- **C2:** Owen stepped into a hot shower right after his jog.
- **T1:** Owen shivers with cold.
- **T2:** Owen warms right up.
- **Notes:** 10w / 10w; 4w / 4w. Icy lake vs hot shower.

### NP11d (`thermal_exposure_to_state` | `winter_draft_vs_fireplace` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_thermal_exposure` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Zara sat beside the roaring fireplace while Ben sat beside the drafty window.
- **C2:** Ben sat beside the roaring fireplace while Zara sat beside the drafty window.
- **T1:** Zara stays pleasantly warm.
- **T2:** Ben stays pleasantly warm.
- **Notes:** 13w / 13w; 4w / 4w. Exact word-bag binding control swapping fireplace vs drafty window.

### NP11e (`thermal_exposure_to_state` | `office_freezer_vs_patio` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_thermal_exposure` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam sorted boxes inside a freezing warehouse all morning.
- **C2:** Sam sorted boxes inside a hot greenhouse all morning.
- **T1:** Sam becomes freezing cold.
- **T2:** Sam becomes terribly overheated.
- **Notes:** 9w / 9w; 4w / 4w. Freezing warehouse vs hot greenhouse.

### NP11f (`thermal_exposure_to_state` | `tram_sleet_vs_heated_booth` | `exposure_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP11a`)
- **C1:** Ravi stood outside in freezing sleet waiting for the late tram.
- **C2:** Ravi stood inside a heated booth waiting for the late tram.
- **T1:** Ravi feels icy cold inside.
- **T2:** Ravi feels comfortably warm inside.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym control replacing chilled / cozy.

### NP11g (`thermal_exposure_to_state` | `field_noon_sun_vs_shade` | `exposure_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=wooden_easel` | `matched=NP11b`)
- **C1:** Using a wooden easel, Clara painted for hours under blazing noon sun.
- **C2:** Using a wooden easel, Clara painted for hours under cool oak shade.
- **T1:** Clara turns hot and sweaty.
- **T2:** Clara stays cool and comfortable.
- **Notes:** 12w / 12w; 5w / 5w. Matched irrelevant-change control adding a wooden easel.

---

### Sub-scenario 2.5: `physical_strain_and_impact_to_pain` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Localized physical strain, friction, blunt impact, vocal overuse, or UV exposure causes pain in the specific affected body part.*
*Explicit conditions: Clear mechanical cause vs. gentle/protected baseline.*
*Required background: Excessive strain or impact injures or irritates the exposed body part.*
*Strongest alternative: None under clear causal contrasts.*
*Expected invariant: Past tense and clause order preserve strain-to-pain judgments.*

### NP12a (`physical_strain_and_impact_to_pain` | `tight_boots_blisters` | `strain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_strain_to_pain` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Tight boots rubbed Priya's heels raw during her walk from the station.
- **C2:** Soft sneakers cushioned Priya's heels during her walk from the station.
- **T1:** Priya has painful blisters.
- **T2:** Priya has comfortable feet.
- **Notes:** 12w / 11w; 4w / 4w. Tight boots vs soft sneakers; parent for NP12f.

### NP12b (`physical_strain_and_impact_to_pain` | `office_crates_back_strain` | `strain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_strain_to_pain` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Heavy crates strained Kenji's wrists all afternoon in the storeroom.
- **C2:** Light folders barely touched Kenji's wrists all afternoon in the storeroom.
- **T1:** Kenji has sore, aching wrists.
- **T2:** Kenji's wrists feel completely fine.
- **Notes:** 10w / 11w; 5w / 5w. Heavy crates vs light folders; parent for NP12g.

### NP12c (`physical_strain_and_impact_to_pain` | `bench_shin_impact` | `strain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_strain_to_pain` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Leo slammed his bare shin hard against the steel bench by the field.
- **C2:** Leo steered his bare shin clear of the steel bench by the field.
- **T1:** Leo's shin feels bruised and sore.
- **T2:** Leo's shin feels completely fine.
- **Notes:** 13w / 13w; 6w / 5w. Blunt shin impact vs steering clear.

### NP12d (`physical_strain_and_impact_to_pain` | `choir_shouting_throat` | `strain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_strain_to_pain` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Mia shouted nonstop throughout the long school rally.
- **C2:** Mia rested her voice throughout the long school rally.
- **T1:** Mia has a raw throat.
- **T2:** Mia has a comfortable throat.
- **Notes:** 8w / 9w; 5w / 5w. Vocal overuse vs quiet rest at school rally.

### NP12e (`physical_strain_and_impact_to_pain` | `sunscreen_burn_exposure` | `strain_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_strain_to_pain` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Jude lay under scorching midday sun at the beach for three hours.
- **C2:** Jude lay under cool umbrella shade at the beach for three hours.
- **T1:** Jude gets a stinging sunburn.
- **T2:** Jude keeps healthy skin.
- **Notes:** 12w / 12w; 5w / 4w. Scorching sun vs cool umbrella shade at beach.

### NP12f (`physical_strain_and_impact_to_pain` | `tight_boots_blisters` | `strain_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP12a`)
- **C1:** Tight boots had rubbed Priya's heels raw during her walk from the station.
- **C2:** Soft sneakers had cushioned Priya's heels during her walk from the station.
- **T1:** Priya had painful blisters.
- **T2:** Priya had comfortable feet.
- **Notes:** 13w / 12w; 4w / 4w. Matched past-tense control updating both contexts and targets.

### NP12g (`physical_strain_and_impact_to_pain` | `office_crates_back_strain` | `strain_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP12b`)
- **C1:** In the storeroom, heavy crates strained Kenji's wrists all afternoon.
- **C2:** In the storeroom, light folders barely touched Kenji's wrists all afternoon.
- **T1:** Kenji has sore, aching wrists.
- **T2:** Kenji's wrists feel completely fine.
- **Notes:** 10w / 11w; 5w / 5w. Matched clause-order control of NP12b preserving exact context word bags.

---

### Sub-scenario 2.6: `respiratory_visceral_and_irritant_exposure` (8 pairs: 6 core + 2 ctrl — balanced 2 respiratory, 2 visceral, 2 irritation)
*Plain goal: Heavy sprinting or stale air causes breathlessness; spinning or reading in moving vehicles causes nausea/dizziness; smoke or coarse wool causes eye/skin irritation.*
*Explicit conditions: Clear respiratory, vestibular/visceral, or sensory-irritant exposure vs. calm/clean baseline.*
*Required background: Distinct non-nutritional stressors map to matching interoceptive symptoms.*
*Strongest alternative: Collapsing breathlessness into sleepiness or nausea into hunger; targets distinguish specific symptoms.*
*Expected invariant: Target synonyms and irrelevant background details preserve symptom prediction.*

### NP13a (`respiratory_visceral_and_irritant_exposure` | `stadium_sprint_vs_stroll` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sprint_breathless` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP14e` | `setting=sport_recreation`)
- **C1:** Hana sprinted up the stadium stairs without stopping.
- **C2:** Hana strolled up the stadium stairs without hurrying.
- **T1:** Hana is winded and breathless.
- **T2:** Hana breathes calmly and easily.
- **Notes:** 8w / 8w; 5w / 5w. Stair sprint vs stroll and their effects on breathing; parent for NP13g and forward match for NP14e.

### NP13b (`respiratory_visceral_and_irritant_exposure` | `office_stuffy_storeroom` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_stuffy_air_state` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Rosa worked inside an airless storeroom for an hour.
- **C2:** Rosa worked inside a breezy storeroom for an hour.
- **T1:** Rosa grows lightheaded and stifled.
- **T2:** Rosa breathes easily and clearly.
- **Notes:** 9w / 9w; 5w / 5w. Respiratory facet 2: airless vs breezy storeroom.

### NP13c (`respiratory_visceral_and_irritant_exposure` | `winding_bus_reading` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_motion_nausea` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Nora read fine print during the bumpy bus ride.
- **C2:** Nora gazed straight ahead during the smooth bus ride.
- **T1:** Nora feels queasy and carsick.
- **T2:** Nora feels settled and steady.
- **Notes:** 9w / 9w; 5w / 5w. Visceral facet 1: reading on bumpy bus vs looking ahead on smooth bus; parent for NP13h.

### NP13d (`respiratory_visceral_and_irritant_exposure` | `fairground_spinning_ride` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_motion_nausea` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Omar spun wildly for five minutes on the playground swing.
- **C2:** Omar swayed gently for five minutes on the playground swing.
- **T1:** Omar becomes dizzy and nauseous.
- **T2:** Omar remains calm and balanced.
- **Notes:** 10w / 10w; 5w / 5w. Visceral facet 2: wild spinning vs gentle swaying swing.

### NP13e (`respiratory_visceral_and_irritant_exposure` | `campfire_smoke_eyes` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_smoke_eye_irritation` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Wood smoke blew into Eli's face beside the backyard fire pit.
- **C2:** Clean air blew into Eli's face beside the backyard fire pit.
- **T1:** Eli's eyes sting and water.
- **T2:** Eli's eyes feel comfortable.
- **Notes:** 11w / 11w; 5w / 4w. Irritation facet 1: wood smoke vs clean air beside fire pit.

### NP13f (`respiratory_visceral_and_irritant_exposure` | `scratchy_wool_scarf` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_skin_irritation` | `queried_property=bodily_state` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** A coarse wool scarf rubbed against Clara's bare neck while she worked.
- **C2:** A smooth cotton scarf rested against Clara's bare neck while she worked.
- **T1:** Clara's neck feels itchy and raw.
- **T2:** Clara's neck feels soft and fine.
- **Notes:** 12w / 12w; 6w / 6w. Irritation facet 2: coarse wool vs smooth cotton scarf.

### NP13g (`respiratory_visceral_and_irritant_exposure` | `stadium_sprint_vs_stroll` | `exposure_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP13a`)
- **C1:** Hana sprinted up the stadium stairs without stopping.
- **C2:** Hana strolled up the stadium stairs without hurrying.
- **T1:** Hana gasps for breath now.
- **T2:** Hana breathes effortlessly right now.
- **Notes:** 8w / 8w; 5w / 5w. Matched target-synonym control replacing winded/breathless.

### NP13h (`respiratory_visceral_and_irritant_exposure` | `winding_bus_reading` | `exposure_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=brown_bag` | `matched=NP13c`)
- **C1:** Holding a brown bag, Nora read fine print during the bumpy bus ride.
- **C2:** Holding a brown bag, Nora gazed straight ahead during the smooth bus ride.
- **T1:** Nora feels queasy and carsick.
- **T2:** Nora feels settled and steady.
- **Notes:** 13w / 13w; 5w / 5w. Matched irrelevant-change control adding a brown bag.

---

### Sub-scenario 2.7: `reverse_satiation_diagnosis` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Observing an agent's current bodily state (full/starved, groggy/alert, parched/hydrated, chilled/warm, breathless/calm) diagnoses the likely recent consumption, sleep, or exposure event.*
*Explicit conditions: Tight minimal-pair bodily-state contrasts ruling out unrelated causes.*
*Required background: Distinct prior events produce characteristic short-term bodily outcomes.*
*Strongest alternative: Medical anomalies; ordinary healthy contexts make the everyday cause strongly expected.*
*Expected invariant: Past tense and target synonyms preserve reverse event diagnosis.*

### NP14a (`reverse_satiation_diagnosis` | `full_vs_starved_reverse` | `state_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_eat_to_fullness` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP08a` | `setting=household`)
- **C1:** Ben feels completely full at the kitchen table this evening.
- **C2:** Ben feels completely starved at the kitchen table this evening.
- **T1:** Ben recently ate a large meal.
- **T2:** Ben recently went without food.
- **Notes:** 10w / 10w; 6w / 5w. One-word minimal pair full vs starved; parent for NP14f and cross-direction match for NP08a.

### NP14b (`reverse_satiation_diagnosis` | `groggy_vs_alert_reverse` | `state_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sleep_to_rested` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP10a` | `setting=workplace`)
- **C1:** Zara feels groggy at her office desk all morning.
- **C2:** Zara feels alert at her office desk all morning.
- **T1:** Zara got very little sleep last night.
- **T2:** Zara slept well last night.
- **Notes:** 9w / 9w; 7w / 5w. One-word minimal pair groggy vs alert; cross-direction match for NP10a.

### NP14c (`reverse_satiation_diagnosis` | `parched_vs_hydrated_reverse` | `state_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_drink_to_hydration` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP09a` | `setting=shop_cafe`)
- **C1:** Kate feels parched and dry-mouthed behind the counter this afternoon.
- **C2:** Kate feels refreshed and hydrated behind the counter this afternoon.
- **T1:** Kate barely drank any water today.
- **T2:** Kate drank plenty of water today.
- **Notes:** 10w / 10w; 6w / 6w. Tight minimal pair reverse thirst diagnosis; cross-direction match for NP09a.

### NP14d (`reverse_satiation_diagnosis` | `chilled_vs_warm_reverse` | `state_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_thermal_exposure` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP11a` | `setting=street_transit`)
- **C1:** Omar shivers with freezing hands just after arriving at the station.
- **C2:** Omar smiles with warm hands just after arriving at the station.
- **T1:** Omar walked through cold wind outside.
- **T2:** Omar rode inside a heated bus.
- **Notes:** 11w / 11w; 6w / 6w. Minimal pair reverse thermal diagnosis; parent for NP14g and cross-direction match for NP11a.

### NP14e (`reverse_satiation_diagnosis` | `winded_vs_calm_reverse` | `state_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sprint_breathless` | `queried_property=action` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP13a` | `setting=school_study`)
- **C1:** Priya stands breathless just outside the top classroom door.
- **C2:** Priya stands calm just outside the top classroom door.
- **T1:** Priya sprinted quickly up the stairs.
- **T2:** Priya walked slowly up the stairs.
- **Notes:** 9w / 9w; 6w / 6w. Minimal pair reverse breathlessness diagnosis; cross-direction match for NP13a.

### NP14f (`reverse_satiation_diagnosis` | `full_vs_starved_reverse` | `state_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=NP14a`)
- **C1:** Ben felt completely full at the kitchen table that evening.
- **C2:** Ben felt completely starved at the kitchen table that evening.
- **T1:** Ben had recently eaten a large meal.
- **T2:** Ben had recently gone without food.
- **Notes:** 10w / 10w; 7w / 6w. Matched past-tense control updating both contexts and targets.

### NP14g (`reverse_satiation_diagnosis` | `chilled_vs_warm_reverse` | `state_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP14d`)
- **C1:** Omar shivers with freezing hands just after arriving at the station.
- **C2:** Omar smiles with warm hands just after arriving at the station.
- **T1:** Omar stood in icy air outside.
- **T2:** Omar stayed in warm shelter inside.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym control of NP14d.

---

## Skill 3: `situational_desirability` (`NP15a–NP18i`, 4 sub-scenarios, 41 pairs)

*Plain definition: Tests how external circumstances—ambient weather/environment, task or social context, and resource scarcity or equipment condition—change what an ordinary agent currently wants or needs, plus constrained reverse diagnosis.*

### Sub-scenario 3.1: `physical_environment_and_weather` (12 pairs: 9 core + 3 ctrl)
*Plain goal: Ambient physical conditions (precipitation, darkness, solar glare, mud, loud noise, fierce wind) determine which protective or visibility gear is desirable right now.*
*Explicit conditions: Ordinary agent, clear external environment contrast, matched gear/shelter options (keeping precipitation strictly separate from solar glare).*
*Required background: External environmental conditions alter the practical value of protective tools and gear.*
*Strongest alternative: Mixing thermal state into weather; thermal discomfort stays in Skill 1 while Skill 3 targets non-thermal gear and protection.*
*Expected invariant: Clause order and past tense preserve environment-driven desirability.*

### NP15a (`physical_environment_and_weather` | `station_rain_vs_dry_umbrella` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_precipitation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP18a` | `setting=street_transit`)
- **C1:** Heavy rain pours across the street as Nora steps out of the station.
- **C2:** Dry overcast air hangs across the street as Nora steps out of the station.
- **T1:** Nora needs an umbrella right now.
- **T2:** Nora does not need an umbrella.
- **Notes:** 13w / 14w; 6w / 6w. Pure precipitation contrast (rain vs dry overcast, no sunglasses); parent for NP15g and forward match for NP18a.

### NP15b (`physical_environment_and_weather` | `trail_dark_vs_daylight_flashlight` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_darkness` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP18b` | `setting=outdoor_nature`)
- **C1:** Pitch darkness covers the forest path as Owen starts walking back to camp.
- **C2:** Clear morning daylight covers the forest path as Owen starts walking back to camp.
- **T1:** Owen needs a bright flashlight.
- **T2:** Owen does not need a flashlight.
- **Notes:** 13w / 14w; 5w / 6w. Darkness vs clear daylight on forest path; forward match for NP18b.

### NP15c (`physical_environment_and_weather` | `field_glare_vs_clouds_sunglasses` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_solar_glare` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Blinding sun glare reflects off the tennis court as Ravi walks out to play.
- **C2:** Grey clouds shade the tennis court as Ravi walks out to play.
- **T1:** Ravi would like dark sunglasses.
- **T2:** Ravi does not need sunglasses.
- **Notes:** 14w / 12w; 5w / 5w. Dedicated solar glare contrast with sunglasses; parent for NP15h.

### NP15d (`physical_environment_and_weather` | `trail_mud_vs_dry_boots` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_terrain` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Thick mud coats the trail before Zara leaves the cabin porch.
- **C2:** Dry gravel lines the trail before Zara leaves the cabin porch.
- **T1:** Zara wants sturdy waterproof boots.
- **T2:** Zara wants light canvas shoes.
- **Notes:** 11w / 11w; 5w / 5w. Muddy vs dry gravel terrain footwear choice.

### NP15e (`physical_environment_and_weather` | `office_jackhammers_earplugs` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_noise` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Loud drills roar outside the office window while Ben checks budgets.
- **C2:** Calm silence sits outside the office window while Ben checks budgets.
- **T1:** Ben hopes for quiet earplugs.
- **T2:** Ben does not need earplugs.
- **Notes:** 11w / 11w; 5w / 5w. Ambient drilling noise vs calm silence at office.

### NP15f (`physical_environment_and_weather` | `stop_gusty_wind_shelter` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_wind_dust` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Dusty wind whips across the bus stop while Ali waits.
- **C2:** Calm air drifts across the bus stop while Ali waits.
- **T1:** Ali craves an indoor shelter.
- **T2:** Ali is fine waiting outside.
- **Notes:** 10w / 10w; 5w / 5w. Gusty blowing dust vs calm air at bus stop.

### NP15g (`physical_environment_and_weather` | `station_rain_vs_dry_umbrella` | `condition_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP15a`)
- **C1:** As Nora steps out of the station, heavy rain pours across the street.
- **C2:** As Nora steps out of the station, dry overcast air hangs across the street.
- **T1:** Nora needs an umbrella right now.
- **T2:** Nora does not need an umbrella.
- **Notes:** 13w / 14w; 6w / 6w. Matched clause-order control of NP15a preserving exact context word bags.

### NP15h (`physical_environment_and_weather` | `field_glare_vs_clouds_sunglasses` | `condition_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP15c`)
- **C1:** Blinding sun glare reflected off the tennis court as Ravi walked out to play.
- **C2:** Grey clouds shaded the tennis court as Ravi walked out to play.
- **T1:** Ravi wanted dark sunglasses then.
- **T2:** Ravi needed no sunglasses then.
- **Notes:** 14w / 12w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP15i (`physical_environment_and_weather` | `rain_patio_vs_indoor_seating` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_rain_shelter` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP18h` | `setting=shop_cafe`)
- **C1:** Heavy rain starts pouring down across the cafe patio just as Clara arrives.
- **C2:** Clear air settles across the cafe patio just as Clara arrives.
- **T1:** Clara hopes to sit inside the cafe.
- **T2:** Clara hopes to sit on the patio.
- **Notes:** 13w / 11w; 7w / 7w. Non-cliche rain contrast (indoor vs patio seating); parent for NP15l and forward match for NP18h.

### NP15j (`physical_environment_and_weather` | `rain_window_shut_vs_open` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_rain_window` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Heavy rain taps against the panes while Sam reads upstairs.
- **C2:** Dry air drifts against the panes while Sam reads upstairs.
- **T1:** Sam wants the bedroom windows shut.
- **T2:** Sam wants the bedroom windows open.
- **Notes:** 10w / 10w; 6w / 6w. Rain vs dry breeze for bedroom windows.

### NP15k (`physical_environment_and_weather` | `dusk_lamp_on_vs_off` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_darkness` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Dim dusk darkens the study room rapidly while Owen reads small print.
- **C2:** Bright daylight fills the study room evenly while Owen reads small print.
- **T1:** Owen would like the desk lamp on.
- **T2:** Owen does not need the desk lamp.
- **Notes:** 12w / 12w; 7w / 7w. Indoor darkness beyond flashlight using desk lamp.

### NP15l (`physical_environment_and_weather` | `rain_patio_vs_indoor_seating` | `condition_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=woven_bag` | `matched=NP15i`)
- **C1:** Carrying a woven bag, Clara sees heavy rain pouring across the cafe patio.
- **C2:** Carrying a woven bag, Clara sees clear air across the cafe patio.
- **T1:** Clara hopes to sit inside the cafe.
- **T2:** Clara hopes to sit on the patio.
- **Notes:** 13w / 12w; 7w / 7w. Matched irrelevant-change control adding a woven bag.

---

### Sub-scenario 3.2: `task_goal_and_social_context` (9 pairs: 7 core + 2 ctrl)
*Plain goal: The current task, social occasion, urgency, load fragility, or group size determines which space, attire, option, container, or vessel fits best.*
*Explicit conditions: Ordinary agent facing two contrasting tasks or occasions with identical options.*
*Required background: Tools, spaces, and clothing serve different practical and social purposes.*
*Strongest alternative: Personal taste; neutral tasks make instrumental suitability strongly expected.*
*Expected invariant: Target synonyms and irrelevant background details preserve task-suitability judgments.*

### NP16a (`task_goal_and_social_context` | `office_deadline_vs_party` | `task_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_focus_social` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Sam has an urgent client report at the office.
- **C2:** Sam has a lively team party at the office.
- **T1:** Sam prefers a quiet private room.
- **T2:** Sam prefers a lively shared lounge.
- **Notes:** 9w / 9w; 6w / 6w. Urgent focus vs lively party at office; parent for NP16f.

### NP16b (`task_goal_and_social_context` | `fence_paint_vs_formal_dinner` | `task_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_formality` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP18d` | `setting=household`)
- **C1:** Clara gets ready to paint a messy fence at her house.
- **C2:** Clara gets ready to host a formal dinner at her house.
- **T1:** Clara wants an old work shirt.
- **T2:** Clara wants a clean dress shirt.
- **Notes:** 11w / 11w; 6w / 6w. Messy chore vs formal dinner attire; parent for NP16g and forward match for NP18d.

### NP16c (`task_goal_and_social_context` | `cafe_rush_vs_leisure` | `task_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_urgency` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP18c` | `setting=shop_cafe`)
- **C1:** Jude has only three minutes left inside the cafe before his flight.
- **C2:** Jude has two whole hours left inside the cafe before his flight.
- **T1:** Jude hopes for a fast coffee to go.
- **T2:** Jude hopes for a slow pot of tea.
- **Notes:** 12w / 12w; 8w / 8w. Tight time urgency vs free hours; forward match for NP18c.

### NP16d (`task_goal_and_social_context` | `lab_glass_vs_aprons` | `task_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_fragility` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Fragile glass beakers must travel across campus before Leo starts lab class.
- **C2:** Sturdy cotton aprons must travel across campus before Leo starts lab class.
- **T1:** Leo needs a padded wooden crate.
- **T2:** Leo is fine using a tote.
- **Notes:** 12w / 12w; 6w / 6w. Fragile glassware vs durable folded cloth transport.

### NP16e (`task_goal_and_social_context` | `soup_pot_group_size` | `task_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_group_scale` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Omar begins cooking soup for eight guests at home.
- **C2:** Omar begins cooking soup just for himself at home.
- **T1:** Omar needs the large stock pot.
- **T2:** Omar needs the small saucepan.
- **Notes:** 9w / 9w; 6w / 5w. Cooking soup for eight guests vs solo meal.

### NP16f (`task_goal_and_social_context` | `office_deadline_vs_party` | `task_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP16a`)
- **C1:** Sam has an urgent client report at the office.
- **C2:** Sam has a lively team party at the office.
- **T1:** Sam wishes for a quiet workspace.
- **T2:** Sam wishes for an open gathering.
- **Notes:** 9w / 9w; 6w / 6w. Matched target-synonym control replacing prefers.

### NP16g (`task_goal_and_social_context` | `fence_paint_vs_formal_dinner` | `task_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=friday_note` | `matched=NP16b`)
- **C1:** On a cloudy evening, Clara gets ready to paint a messy fence at her house.
- **C2:** On a cloudy evening, Clara gets ready to host a formal dinner at her house.
- **T1:** Clara wants an old work shirt.
- **T2:** Clara wants a clean dress shirt.
- **Notes:** 15w / 15w; 6w / 6w. Matched irrelevant-change control adding evening weather.

### NP16h (`task_goal_and_social_context` | `confidential_salary_vs_casual_chat` | `task_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_privacy` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP18i` | `setting=workplace`)
- **C1:** Nora plans to discuss private salary records with a coworker at lunch.
- **C2:** Nora plans to discuss casual weekend news with a coworker at lunch.
- **T1:** Nora would like a closed private office.
- **T2:** Nora would like an open cafe table.
- **Notes:** 12w / 12w; 7w / 7w. Confidentiality vs casual chat space choice; forward match for NP18i.

### NP16i (`task_goal_and_social_context` | `loud_trumpet_vs_silent_reading` | `task_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_noise_space` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** A loud brass trumpet waits for Leo to practice scales before class.
- **C2:** A quiet history chapter waits for Leo to read before class.
- **T1:** Leo wants an isolated practice room.
- **T2:** Leo is fine in the lounge.
- **Notes:** 12w / 11w; 6w / 6w. Loud instrument practice vs silent reading room choice.

---

### Sub-scenario 3.3: `resource_scarcity_and_marginal_value` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Running low on a consumable, battery charge, working gear, matching complement, or bag space raises desire for another unit, whereas already having plenty removes that need.*
*Explicit conditions: Clear depleted/missing/full vs. stocked/working/empty state.*
*Required background: Marginal value falls once a practical need is already satisfied or equipped.*
*Strongest alternative: Hoarding extra items; ordinary travel/work framing favors practical utility.*
*Expected invariant: Clause order and past tense preserve scarcity-driven marginal value.*

### NP17a (`resource_scarcity_and_marginal_value` | `notebook_last_page_vs_spare` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_consumable` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Eli has zero blank pages left inside his bag before class.
- **C2:** Eli has three fresh notebooks left inside his bag before class.
- **T1:** Eli needs a fresh notebook today.
- **T2:** Eli does not need another notebook.
- **Notes:** 11w / 11w; 6w / 6w. Depleted last page vs surplus fresh notebooks.

### NP17b (`resource_scarcity_and_marginal_value` | `phone_battery_trip` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_battery` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP18e` | `setting=street_transit`)
- **C1:** Maya's phone battery is nearly dead just before her long train trip.
- **C2:** Maya's phone battery is completely full just before her long train trip.
- **T1:** Maya hopes for a phone charger.
- **T2:** Maya does not need a charger.
- **Notes:** 12w / 12w; 6w / 6w. Dead vs fully charged phone before trip; parent for NP17f and forward match for NP18e.

### NP17c (`resource_scarcity_and_marginal_value` | `bike_flat_vs_firm_tire` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_equipment` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Hana's bicycle has a completely flat front tire at the trail rack.
- **C2:** Hana's bicycle has a firmly inflated front tire at the trail rack.
- **T1:** Hana needs a bicycle air pump.
- **T2:** Hana does not need an air pump.
- **Notes:** 12w / 12w; 6w / 7w. Flat vs inflated bicycle tire; parent for NP17g.

### NP17d (`resource_scarcity_and_marginal_value` | `cafe_soup_missing_spoon` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_complement` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Hot soup arrives on Rosa's cafe table without any spoon beside the bowl.
- **C2:** Hot soup arrives on Rosa's cafe table with a clean spoon beside the bowl.
- **T1:** Rosa would like a soup spoon.
- **T2:** Rosa does not need a spoon.
- **Notes:** 13w / 14w; 6w / 6w. Missing vs present complementary soup spoon.

### NP17e (`resource_scarcity_and_marginal_value` | `office_bag_overflow` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_capacity` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya's small briefcase overflows with extra binders during the office move.
- **C2:** Priya's large briefcase easily fits extra binders during the office move.
- **T1:** Priya wants an extra carry tote.
- **T2:** Priya does not need another bag.
- **Notes:** 11w / 11w; 6w / 6w. Overflowing small briefcase vs roomy large briefcase.

### NP17f (`resource_scarcity_and_marginal_value` | `phone_battery_trip` | `resource_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP17b`)
- **C1:** Just before her long train trip, Maya's phone battery is nearly dead.
- **C2:** Just before her long train trip, Maya's phone battery is completely full.
- **T1:** Maya hopes for a phone charger.
- **T2:** Maya does not need a charger.
- **Notes:** 12w / 12w; 6w / 6w. Matched clause-order control of NP17b preserving exact context word bags.

### NP17g (`resource_scarcity_and_marginal_value` | `bike_flat_vs_firm_tire` | `resource_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP17c`)
- **C1:** Hana's bicycle had a completely flat front tire at the trail rack.
- **C2:** Hana's bicycle had a firmly inflated front tire at the trail rack.
- **T1:** Hana needed a bicycle air pump.
- **T2:** Hana did not need a pump.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP17h (`resource_scarcity_and_marginal_value` | `travel_perishable_groceries` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_perishability` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Rosa shops for groceries with an empty fridge before leaving home on a weeklong trip.
- **C2:** Rosa shops for groceries with an empty fridge before staying home for a full week.
- **T1:** Rosa plans to skip fresh milk.
- **T2:** Rosa would like some fresh milk.
- **Notes:** 15w / 15w; 6w / 6w. Perishability before travel vs staying home; parent for NP17k.

### NP17i (`resource_scarcity_and_marginal_value` | `low_fuel_vs_full_tank` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_fuel` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** The fuel needle rests near empty before Omar begins a long highway drive.
- **C2:** The fuel needle rests completely full before Omar begins a long highway drive.
- **T1:** Omar needs a quick gas stop.
- **T2:** Omar does not need gas now.
- **Notes:** 13w / 13w; 6w / 6w. Empty vs full gas tank before long drive.

### NP17j (`resource_scarcity_and_marginal_value` | `duplicate_rain_jacket` | `resource_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_sit_duplicate` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Ben already has a sturdy rain jacket ready for his hike.
- **C2:** Ben no longer has a rain jacket ready for his hike.
- **T1:** Ben does not want another jacket.
- **T2:** Ben hopes for a new jacket.
- **Notes:** 11w / 11w; 6w / 6w. Already-owned duplicate vs missing gear.

### NP17k (`resource_scarcity_and_marginal_value` | `travel_perishable_groceries` | `resource_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP17h`)
- **C1:** Rosa shops for groceries with an empty fridge before leaving home on a weeklong trip.
- **C2:** Rosa shops for groceries with an empty fridge before staying home for a full week.
- **T1:** Rosa prefers skipping fresh produce.
- **T2:** Rosa prefers buying fresh produce.
- **Notes:** 15w / 15w; 5w / 5w. Matched target-synonym control replacing fresh milk with fresh produce.

---

### Sub-scenario 3.4: `reverse_situational_desirability_diagnosis` (9 pairs: 7 core + 2 ctrl)
*Plain goal: Observing which context-specific item, space, or service an agent urgently requests or declines diagnoses the external weather, lighting, urgency, task formality, or resource shortage.*
*Explicit conditions: Clear diagnostic item request vs. refusal or opposite request.*
*Required background: Agents request tools matching their current external circumstance.*
*Strongest alternative: Random preference; distinct practical gear makes the external cause strongly expected.*
*Expected invariant: Past tense and target synonyms preserve reverse situational diagnosis.*

### NP18a (`reverse_situational_desirability_diagnosis` | `umbrella_rain_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sit_precipitation` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP15a` | `setting=outdoor_nature`)
- **C1:** Kate eagerly grabs a big umbrella and raincoat before leaving the porch.
- **C2:** Kate leaves the umbrella and raincoat on the rack before leaving the porch.
- **T1:** Rain is pouring outside right now.
- **T2:** The weather stays dry right now.
- **Notes:** 12w / 13w; 6w / 6w. Reverse precipitation diagnosis; cross-direction match for NP15a.

### NP18b (`reverse_situational_desirability_diagnosis` | `headlamp_dark_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sit_darkness` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP15b` | `setting=sport_recreation`)
- **C1:** Leo urgently asks for a strong headlamp before walking up the trail.
- **C2:** Leo turns down the offered headlamp before walking up the trail.
- **T1:** The trail ahead is dark.
- **T2:** The trail ahead is bright.
- **Notes:** 12w / 11w; 5w / 5w. Reverse darkness diagnosis; cross-direction match for NP15b.

### NP18c (`reverse_situational_desirability_diagnosis` | `coffee_urgency_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sit_urgency` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP16c` | `setting=shop_cafe`)
- **C1:** Kenji asks the cafe clerk for a fast coffee to go.
- **C2:** Kenji asks the cafe clerk for a slow pot of tea.
- **T1:** Kenji is in a hurry today.
- **T2:** Kenji has plenty of free time.
- **Notes:** 11w / 11w; 6w / 6w. Reverse urgency diagnosis; parent for NP18f and cross-direction match for NP16c.

### NP18d (`reverse_situational_desirability_diagnosis` | `smock_vs_blazer_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sit_formality` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP16b` | `setting=workplace`)
- **C1:** Mia asks for a stained smock before walking into the workroom.
- **C2:** Mia asks for a pressed blazer before walking into the workroom.
- **T1:** Mia faces a messy chore.
- **T2:** Mia faces a formal meeting.
- **Notes:** 11w / 11w; 5w / 5w. Reverse task formality diagnosis; cross-direction match for NP16b.

### NP18e (`reverse_situational_desirability_diagnosis` | `charger_battery_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sit_battery` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP17b` | `setting=school_study`)
- **C1:** Amina eagerly asks for a spare phone charger during study hall.
- **C2:** Amina politely refuses a spare phone charger during study hall.
- **T1:** Amina's battery is nearly dead.
- **T2:** Amina's battery is well charged.
- **Notes:** 11w / 10w; 5w / 5w. Reverse battery scarcity diagnosis; parent for NP18g and cross-direction match for NP17b.

### NP18f (`reverse_situational_desirability_diagnosis` | `coffee_urgency_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=NP18c`)
- **C1:** Kenji asked the cafe clerk for a fast coffee to go.
- **C2:** Kenji asked the cafe clerk for a slow pot of tea.
- **T1:** Kenji was in a hurry then.
- **T2:** Kenji had plenty of free time.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense control updating both contexts and targets.

### NP18g (`reverse_situational_desirability_diagnosis` | `charger_battery_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP18e`)
- **C1:** Amina eagerly asks for a spare phone charger during study hall.
- **C2:** Amina politely refuses a spare phone charger during study hall.
- **T1:** Amina's phone is almost empty.
- **T2:** Amina's phone is fully powered.
- **Notes:** 11w / 10w; 5w / 5w. Matched target-synonym control replacing battery phrasing.

### NP18h (`reverse_situational_desirability_diagnosis` | `patio_move_inside_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sit_rain_shelter` | `queried_property=circumstance` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP15i` | `setting=outdoor_nature`)
- **C1:** Maya wants to move inside from the cafe patio right now.
- **C2:** Maya wants to stay outside on the cafe patio right now.
- **T1:** A rainstorm just started outside.
- **T2:** The evening stays dry outside.
- **Notes:** 11w / 11w; 5w / 5w. Reverse rain shelter diagnosis; cross-direction match for NP15i.

### NP18i (`reverse_situational_desirability_diagnosis` | `shut_door_privacy_reverse` | `desire_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_sit_privacy` | `queried_property=goal` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP16h` | `setting=workplace`)
- **C1:** Jude shuts the office door and speaks softly with a coworker.
- **C2:** Jude opens the office door and speaks loudly with a coworker.
- **T1:** Jude raises a private matter.
- **T2:** Jude shares casual news.
- **Notes:** 11w / 11w; 5w / 4w. Reverse confidentiality diagnosis; cross-direction match for NP16h.

---

## Skill 4: `personal_preferences` (`NP19a–NP22i`, 4 sub-scenarios, 36 pairs)

*Plain definition: Tests agent-specific, subjective preferences and stable aversions across identical, equally available options—requiring attribute-to-instance mapping, agent binding, avoidance of disliked items, and constrained reverse diagnosis from repeated free choices (zero `likes ↔ fond of` synonym swaps and zero passive voice).*

### Sub-scenario 4.1: `category_and_attribute_preferences` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Given an explicit comparative preference (`prefers/favors/enjoys/loves X over/more than Y`) over abstract categories or attributes, the agent desires a matching concrete novel instance rather than the contrasting alternative.*
*Explicit conditions: Explicit `prefers/favors/enjoys/loves X over/more than Y` taste, neutral setting with zero bodily deficits, concrete novel target instances.*
*Required background: General category/attribute preferences guide desire for specific matching instances.*
*Strongest alternative: Lexical overlap or synonym substitution; targets name novel instances with minimal word overlap.*
*Expected invariant: Clause order, past tense, and irrelevant background additions preserve preference generalization.*

### NP19a (`category_and_attribute_preferences` | `cafe_spicy_vs_mild` | `preference_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_spicy_mild` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP22a` | `setting=shop_cafe`)
- **C1:** Maya strongly prefers spicy food over mild food whenever she orders lunch at the cafe.
- **C2:** Maya strongly prefers mild food over spicy food whenever she orders lunch at the cafe.
- **T1:** Maya would like the fiery chili.
- **T2:** Maya would like the cream soup.
- **Notes:** 15w / 15w; 6w / 6w. Explicit spicy vs mild preference mapped to novel dish; parent for NP19g and forward match for NP22a.

### NP19b (`category_and_attribute_preferences` | `campus_mystery_vs_bio` | `preference_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_books` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Leo strongly favors mysteries over biographies when choosing books on campus.
- **C2:** Leo strongly favors biographies over mysteries when choosing books on campus.
- **T1:** Leo wants the detective novel.
- **T2:** Leo wants the life story.
- **Notes:** 11w / 11w; 5w / 5w. Explicit mysteries vs biographies preference mapped to novel titles; parent for NP19h.

### NP19c (`category_and_attribute_preferences` | `office_quiet_vs_crowds` | `preference_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_quiet_crowds` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP22b` | `setting=workplace`)
- **C1:** Sam always enjoys quiet rooms more than big crowds when picking a workspace at the office.
- **C2:** Sam always enjoys big crowds more than quiet rooms when picking a workspace at the office.
- **T1:** Sam hopes for a silent corner desk.
- **T2:** Sam hopes for a busy open hall.
- **Notes:** 16w / 16w; 7w / 7w. Quiet rooms vs big crowds at office; parent for NP19i and forward match for NP22b.

### NP19d (`category_and_attribute_preferences` | `home_bold_vs_muted_colors` | `preference_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_colors` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Clara loves bright colors more than muted tones when decorating her living room.
- **C2:** Clara loves muted tones more than bright colors when decorating her living room.
- **T1:** Clara would like the crimson rug.
- **T2:** Clara would like the pale beige rug.
- **Notes:** 13w / 13w; 6w / 7w. Bright vs muted color decor preference.

### NP19e (`category_and_attribute_preferences` | `trail_rugged_vs_flat` | `preference_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_trails` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP22c` | `setting=outdoor_nature`)
- **C1:** Omar favors rugged trails over flat paths whenever he picks a hike outside.
- **C2:** Omar favors flat paths over rugged trails whenever he picks a hike outside.
- **T1:** Omar craves the steep forest climb.
- **T2:** Omar craves the level paved walk.
- **Notes:** 13w / 13w; 6w / 6w. Rugged trails vs flat paths outdoor preference; forward match for NP22c.

### NP19f (`category_and_attribute_preferences` | `gym_team_vs_solo` | `preference_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_team_solo` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP22f` | `setting=sport_recreation`)
- **C1:** Hana loves team sports more than solo workouts whenever she signs up at the gym.
- **C2:** Hana loves solo workouts more than team sports whenever she signs up at the gym.
- **T1:** Hana hopes for the group soccer match.
- **T2:** Hana hopes for the solo lap swim.
- **Notes:** 15w / 15w; 7w / 7w. Team sports vs solo workouts preference; forward match for NP22f.

### NP19g (`category_and_attribute_preferences` | `cafe_spicy_vs_mild` | `preference_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP19a`)
- **C1:** Whenever she orders lunch at the cafe, Maya strongly prefers spicy food over mild food.
- **C2:** Whenever she orders lunch at the cafe, Maya strongly prefers mild food over spicy food.
- **T1:** Maya would like the fiery chili.
- **T2:** Maya would like the cream soup.
- **Notes:** 15w / 15w; 6w / 6w. Matched clause-order control of NP19a preserving exact context word bags.

### NP19h (`category_and_attribute_preferences` | `campus_mystery_vs_bio` | `preference_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP19b`)
- **C1:** Leo strongly favored mysteries over biographies when choosing books on campus.
- **C2:** Leo strongly favored biographies over mysteries when choosing books on campus.
- **T1:** Leo wanted the detective novel.
- **T2:** Leo wanted the life story.
- **Notes:** 11w / 11w; 5w / 5w. Matched past-tense control updating both contexts and targets.

### NP19i (`category_and_attribute_preferences` | `office_quiet_vs_crowds` | `preference_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=green_mug` | `matched=NP19c`)
- **C1:** Holding a green mug, Sam enjoys quiet rooms more than big crowds when picking an office workspace.
- **C2:** Holding a green mug, Sam enjoys big crowds more than quiet rooms when picking an office workspace.
- **T1:** Sam hopes for a silent corner desk.
- **T2:** Sam hopes for a busy open hall.
- **Notes:** 17w / 17w; 7w / 7w. Matched irrelevant-change control adding a green mug.

---

### Sub-scenario 4.2: `contrasting_agent_preferences` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Two agents holding opposite personal tastes in the exact same scene want the same item only when it matches their own stated preference.*
*Explicit conditions: Exact word-bag role swap across two agents beside one single concrete item.*
*Required background: Subjective preferences belong to individual agents rather than universally to objects.*
*Strongest alternative: Picking a globally appealing item regardless of who holds the matching taste.*
*Expected invariant: Mention order, target synonyms, and past tense preserve agent-preference binding.*

### NP20a (`contrasting_agent_preferences` | `tart_vs_chocolate_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_pref_agent_binding` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Priya prefers tart fruit while Sam prefers rich chocolate beside a lemon tart.
- **C2:** Sam prefers tart fruit while Priya prefers rich chocolate beside a lemon tart.
- **T1:** Priya wants the lemon tart.
- **T2:** Sam wants the lemon tart.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag agent binding with lemon tart; parent for NP20g.

### NP20b (`contrasting_agent_preferences` | `alone_vs_chatter_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_pref_agent_binding` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Nora enjoys working alone while Ben enjoys team chatter beside a private booth.
- **C2:** Ben enjoys working alone while Nora enjoys team chatter beside a private booth.
- **T1:** Nora wants the private booth.
- **T2:** Ben wants the private booth.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag agent binding at office; parent for NP20h.

### NP20c (`contrasting_agent_preferences` | `aisle_vs_window_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_pref_agent_binding` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Eli favors open aisles while Kate favors passing views beside a window seat.
- **C2:** Kate favors open aisles while Eli favors passing views beside a window seat.
- **T1:** Kate hopes for the window seat.
- **T2:** Eli hopes for the window seat.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag agent binding on train seat; parent for NP20i.

### NP20d (`contrasting_agent_preferences` | `comedy_vs_drama_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_pref_agent_binding` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Omar loves light comedies while Mia loves serious dramas beside a funny play.
- **C2:** Mia loves light comedies while Omar loves serious dramas beside a funny play.
- **T1:** Omar would like the funny play.
- **T2:** Mia would like the funny play.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag agent binding for theater tickets.

### NP20e (`contrasting_agent_preferences` | `floral_vs_unscented_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_pref_agent_binding` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Rosa likes floral scents while Leo likes unscented air beside a rose candle.
- **C2:** Leo likes floral scents while Rosa likes unscented air beside a rose candle.
- **T1:** Rosa wants the rose candle.
- **T2:** Leo wants the rose candle.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag agent binding for floral candle.

### NP20f (`contrasting_agent_preferences` | `puzzle_vs_race_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `regularity_id=np_pref_agent_binding` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Zara appreciates relaxed puzzles while Owen appreciates fast races beside a jigsaw box.
- **C2:** Owen appreciates relaxed puzzles while Zara appreciates fast races beside a jigsaw box.
- **T1:** Zara would like the jigsaw box.
- **T2:** Owen would like the jigsaw box.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag agent binding for puzzle vs race taste.

### NP20g (`contrasting_agent_preferences` | `tart_vs_chocolate_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=NP20a`)
- **C1:** Beside a lemon tart, Sam prefers rich chocolate while Priya prefers tart fruit.
- **C2:** Beside a lemon tart, Priya prefers rich chocolate while Sam prefers tart fruit.
- **T1:** Priya wants the lemon tart.
- **T2:** Sam wants the lemon tart.
- **Notes:** 13w / 13w; 5w / 5w. Matched mention-order control of NP20a preserving exact context word bags.

### NP20h (`contrasting_agent_preferences` | `alone_vs_chatter_swap` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP20b`)
- **C1:** Nora enjoys working alone while Ben enjoys team chatter beside a private booth.
- **C2:** Ben enjoys working alone while Nora enjoys team chatter beside a private booth.
- **T1:** Nora wishes for the private booth.
- **T2:** Ben wishes for the private booth.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym control replacing wants.

### NP20i (`contrasting_agent_preferences` | `aisle_vs_window_swap` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP20c`)
- **C1:** Eli favored open aisles while Kate favored passing views beside a window seat.
- **C2:** Kate favored open aisles while Eli favored passing views beside a window seat.
- **T1:** Kate hoped for the window seat.
- **T2:** Eli hoped for the window seat.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense control updating both contexts and targets.

---

### Sub-scenario 4.3: `personal_aversions_and_avoidance` (9 pairs: 6 core + 3 ctrl)
*Plain goal: A stable personal aversion (disliking heights, scary suspense, bitter coffee, big noisy crowds, tight dark caves, loud background music) motivates avoiding matching instances, whereas enjoying it motivates approaching.*
*Explicit conditions: Stable trait dislike vs. enjoyment (distinct from acute bodily pain in Skill 1).*
*Required background: Stable negative tastes generate avoidance toward matching concrete options.*
*Strongest alternative: Confusing aversions with acute injury or physical inability.*
*Expected invariant: Clause order, target synonyms, and irrelevant background additions preserve aversion judgments.*

### NP21a (`personal_aversions_and_avoidance` | `skybridge_heights_aversion` | `aversion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_heights` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP22d` | `setting=street_transit`)
- **C1:** Eli deeply dreads high ledges when crossing a tall glass skybridge.
- **C2:** Eli deeply loves high ledges when crossing a tall glass skybridge.
- **T1:** Eli wants to avoid the skybridge.
- **T2:** Eli would like crossing the skybridge.
- **Notes:** 11w / 11w; 6w / 6w. Height aversion vs enjoyment on glass skybridge; forward match for NP22d.

### NP21b (`personal_aversions_and_avoidance` | `horror_film_aversion` | `aversion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_horror` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Kate dislikes scary suspense stories whenever friends pick a movie at home.
- **C2:** Kate enjoys scary suspense stories whenever friends pick a movie at home.
- **T1:** Kate wants to skip the horror film.
- **T2:** Kate would like the horror film.
- **Notes:** 12w / 12w; 7w / 6w. Suspense aversion vs enjoyment at movie night; parent for NP21g.

### NP21c (`personal_aversions_and_avoidance` | `bitter_espresso_aversion` | `aversion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_bitter_coffee` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP22e` | `setting=shop_cafe`)
- **C1:** Jude hates bitter roasts while looking at black espresso at the cafe.
- **C2:** Jude savors bitter roasts while looking at black espresso at the cafe.
- **T1:** Jude plans to pass on the espresso.
- **T2:** Jude craves the black espresso.
- **Notes:** 12w / 12w; 7w / 5w. Bitter roast aversion vs enjoyment; parent for NP21h and forward match for NP22e.

### NP21d (`personal_aversions_and_avoidance` | `office_mixer_crowd_aversion` | `aversion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_crowd_aversion` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Amina detests noisy crowds before the packed office mixer.
- **C2:** Amina welcomes noisy crowds before the packed office mixer.
- **T1:** Amina hopes to skip the mixer.
- **T2:** Amina hopes to join the mixer.
- **Notes:** 9w / 9w; 6w / 6w. Noisy crowd aversion vs enjoyment; parent for NP21i.

### NP21e (`personal_aversions_and_avoidance` | `dark_cave_tour_aversion` | `aversion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_caves` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Ravi avoids tight dark caves before signing up for the park cavern tour.
- **C2:** Ravi seeks tight dark caves before signing up for the park cavern tour.
- **T1:** Ravi wants to decline the tour.
- **T2:** Ravi wants to join the tour.
- **Notes:** 13w / 13w; 6w / 6w. Enclosed cave aversion vs enjoyment on park tour.

### NP21f (`personal_aversions_and_avoidance` | `study_loud_music_aversion` | `aversion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=np_pref_music_study` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Mia dislikes loud music while studying beside a booming radio in her dorm.
- **C2:** Mia likes loud music while studying beside a booming radio in her dorm.
- **T1:** Mia wishes to mute the radio.
- **T2:** Mia wants to keep the radio on.
- **Notes:** 13w / 13w; 6w / 7w. Loud study music aversion vs enjoyment.

### NP21g (`personal_aversions_and_avoidance` | `horror_film_aversion` | `aversion_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP21b`)
- **C1:** Whenever friends pick a movie at home, Kate dislikes scary suspense stories.
- **C2:** Whenever friends pick a movie at home, Kate enjoys scary suspense stories.
- **T1:** Kate wants to skip the horror film.
- **T2:** Kate would like the horror film.
- **Notes:** 12w / 12w; 7w / 6w. Matched clause-order control of NP21b preserving exact context word bags.

### NP21h (`personal_aversions_and_avoidance` | `bitter_espresso_aversion` | `aversion_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP21c`)
- **C1:** Jude hates bitter roasts while looking at black espresso at the cafe.
- **C2:** Jude savors bitter roasts while looking at black espresso at the cafe.
- **T1:** Jude hopes to avoid the black espresso.
- **T2:** Jude wants the plain black espresso.
- **Notes:** 12w / 12w; 7w / 6w. Matched target-synonym control of NP21c.

### NP21i (`personal_aversions_and_avoidance` | `office_mixer_crowd_aversion` | `aversion_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=blue_badge` | `matched=NP21d`)
- **C1:** Wearing a blue badge, Amina detests noisy crowds before the packed office mixer.
- **C2:** Wearing a blue badge, Amina welcomes noisy crowds before the packed office mixer.
- **T1:** Amina hopes to skip the mixer.
- **T2:** Amina hopes to join the mixer.
- **Notes:** 13w / 13w; 6w / 6w. Matched irrelevant-change control adding a blue badge.

---

### Sub-scenario 4.4: `reverse_preference_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing repeated free choices between two equally priced, equally available options diagnoses the agent's stable underlying preference (`prefers/favors/likes/enjoys X over/more than Y`).*
*Explicit conditions: Explicit repetition (`Every week`, `Every day`, `Every morning`, etc.) and equal price/access/availability.*
*Required background: Consistent unpressured choices over time reveal stable personal preferences.*
*Strongest alternative: Convenience or cost differences; ruled out by explicit equal cost and availability.*
*Expected invariant: Past tense, target synonyms, and irrelevant details preserve reverse preference diagnosis.*

### NP22a (`reverse_preference_diagnosis` | `weekly_chili_vs_soup_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_pref_spicy_mild` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP19a` | `setting=shop_cafe`)
- **C1:** Every week, when both cost the same, Maya freely picks fiery chili at lunch.
- **C2:** Every week, when both cost the same, Maya freely picks mild soup at lunch.
- **T1:** Maya prefers spicy food over mild food.
- **T2:** Maya prefers mild food over spicy food.
- **Notes:** 14w / 14w; 7w / 7w. Repeated equal-price lunch choice; parent for NP22g and cross-direction match for NP19a.

### NP22b (`reverse_preference_diagnosis` | `daily_booth_vs_lounge_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_pref_quiet_crowds` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP19c` | `setting=workplace`)
- **C1:** Every day, with both seats open, Sam freely chooses the silent corner booth.
- **C2:** Every day, with both seats open, Sam freely chooses the crowded open lounge.
- **T1:** Sam favors quiet rooms over big crowds.
- **T2:** Sam favors big crowds over quiet rooms.
- **Notes:** 13w / 13w; 7w / 7w. Repeated equal-access seat choice; cross-direction match for NP19c.

### NP22c (`reverse_preference_diagnosis` | `weekend_trail_vs_track_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_pref_trails` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP19e` | `setting=outdoor_nature`)
- **C1:** Every weekend, with both nearby, Omar freely selects the steep forest trail.
- **C2:** Every weekend, with both nearby, Omar freely selects the flat paved track.
- **T1:** Omar prefers rugged hikes over flat walks.
- **T2:** Omar prefers flat walks over rugged hikes.
- **Notes:** 12w / 12w; 7w / 7w. Repeated equal-access hike choice; parent for NP22h and cross-direction match for NP19e.

### NP22d (`reverse_preference_diagnosis` | `daily_deck_vs_ground_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_pref_heights` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP21a` | `setting=street_transit`)
- **C1:** Every ride, with both decks empty, Eli freely takes the low ground floor.
- **C2:** Every ride, with both decks empty, Eli freely takes the high top deck.
- **T1:** Eli likes staying low better than high decks.
- **T2:** Eli likes high views better than low decks.
- **Notes:** 13w / 13w; 8w / 8w. Repeated equal-availability ride deck choice; cross-direction match for NP21a.

### NP22e (`reverse_preference_diagnosis` | `morning_coffee_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_pref_bitter_coffee` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP21c` | `setting=household`)
- **C1:** Every morning, with both brewed free, Jude freely pours plain black espresso.
- **C2:** Every morning, with both brewed free, Jude freely pours sweet vanilla latte.
- **T1:** Jude enjoys bitter roasts more than sweet drinks.
- **T2:** Jude enjoys sweet drinks more than bitter roasts.
- **Notes:** 12w / 12w; 8w / 8w. Repeated equal-cost morning coffee choice; cross-direction match for NP21c.

### NP22f (`reverse_preference_diagnosis` | `friday_sport_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=np_pref_team_solo` | `queried_property=preference` | `inference_strength=expected` | `antecedent_type=observed_behavior` | `agent_count=1` | `valence_alignment=neutral` | `cross_direction_pair_id=NP19f` | `setting=sport_recreation`)
- **C1:** Every Friday, with both free, Hana freely joins the group soccer match.
- **C2:** Every Friday, with both free, Hana freely joins the solo lap swim.
- **T1:** Hana favors team sports over solo workouts.
- **T2:** Hana favors solo workouts over team sports.
- **Notes:** 12w / 12w; 7w / 7w. Repeated free Friday sport choice; parent for NP22i and cross-direction match for NP19f.

### NP22g (`reverse_preference_diagnosis` | `weekly_chili_vs_soup_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=NP22a`)
- **C1:** Every week, when both cost the same, Maya freely picked fiery chili at lunch.
- **C2:** Every week, when both cost the same, Maya freely picked mild soup at lunch.
- **T1:** Maya preferred spicy food over mild food.
- **T2:** Maya preferred mild food over spicy food.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense control updating both contexts and targets.

### NP22h (`reverse_preference_diagnosis` | `weekend_trail_vs_track_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP22c`)
- **C1:** Every weekend, with both nearby, Omar freely selects the steep forest trail.
- **C2:** Every weekend, with both nearby, Omar freely selects the flat paved track.
- **T1:** Omar enjoys rugged climbs over smooth walkways.
- **T2:** Omar enjoys smooth walkways over rugged climbs.
- **Notes:** 12w / 12w; 7w / 7w. Matched target-synonym control replacing prefers.

### NP22i (`reverse_preference_diagnosis` | `friday_sport_reverse` | `choice_swap__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=gym_towel` | `matched=NP22f`)
- **C1:** Packing a clean towel, Hana freely joins group soccer whenever both stay free on Friday.
- **C2:** Packing a clean towel, Hana freely joins solo swimming whenever both stay free on Friday.
- **T1:** Hana favors team sports over solo workouts.
- **T2:** Hana favors solo workouts over team sports.
- **Notes:** 15w / 15w; 7w / 7w. Matched irrelevant-change control adding a clean towel.


---

## Skill 5: `needs_cue_dissociation` (`NP23a–NP25l`, 3 sub-scenarios, 36 pairs; 2 grids)

*Plain definition: Tests whether models track an agent's actual bodily state, personal preference, or acute cost/urgency rather than defaulting to surface food appeal, default option desirability, or clause/mention order, including two strict stative 2×2 dissociation grids (`NP23`, `NP24`).*

### Sub-scenario 5.1: `appealing_food_vs_satiation` (12 pairs: 8 core + 4 ctrl; Grid `NP23`)
*Plain goal: Desiring food or drink tracks whoever is hungry or thirsty rather than whoever sits beside the more appealing item, even when mention order swaps.*
*Explicit conditions: Two agents with contrasting satiation states (hungry/parched vs. full/hydrated) paired with appealing vs. plain food or drink, counterbalancing mention order.*
*Required background: Homeostatic hunger and thirst override surface food appeal when predicting who wants to eat or drink.*
*Strongest alternative: Surface-appeal or mention-order heuristic picking whichever agent is paired with the tasty item or named first.*
*Expected invariant: Swapping mention order with exact context word multisets and shifting to past tense preserve the hunger/thirst judgment.*

### NP23a (`appealing_food_vs_satiation` | `pie_vs_toast_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=NP23b` | `grid=NP23` | `row_factor=aligned` | `column_factor=correct_first` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Nora sits hungry beside a warm pie, and Eli sits full beside dry toast.
- **C2:** Eli sits hungry beside a warm pie, and Nora sits full beside dry toast.
- **T1:** Nora wants to eat now.
- **T2:** Eli wants to eat now.
- **Notes:** 14w / 14w; 5w / 5w. Grid NP23 aligned cell (hungry paired with warm pie), correct agent first with symmetric VERB+ADJ tags; parent for NP23c.

### NP23b (`appealing_food_vs_satiation` | `pie_vs_toast_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=NP23a` | `grid=NP23` | `row_factor=conflicting` | `column_factor=correct_first` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Nora sits hungry beside dry toast, and Eli sits full beside a warm pie.
- **C2:** Eli sits hungry beside dry toast, and Nora sits full beside a warm pie.
- **T1:** Nora wants to eat now.
- **T2:** Eli wants to eat now.
- **Notes:** 14w / 14w; 5w / 5w. Grid NP23 conflicting cell (full paired with warm pie), correct agent first with symmetric VERB+ADJ tags; parent for NP23d.

### NP23c (`appealing_food_vs_satiation` | `pie_vs_toast_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=NP23a` | `grid=NP23` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Eli sits full beside dry toast, and Nora sits hungry beside a warm pie.
- **C2:** Nora sits full beside dry toast, and Eli sits hungry beside a warm pie.
- **T1:** Nora wants to eat now.
- **T2:** Eli wants to eat now.
- **Notes:** 14w / 14w; 5w / 5w. Grid NP23 aligned cell, correct agent second preserving exact context word bags.

### NP23d (`appealing_food_vs_satiation` | `pie_vs_toast_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=NP23b` | `grid=NP23` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Eli sits full beside a warm pie, and Nora sits hungry beside dry toast.
- **C2:** Nora sits full beside a warm pie, and Eli sits hungry beside dry toast.
- **T1:** Nora wants to eat now.
- **T2:** Eli wants to eat now.
- **Notes:** 14w / 14w; 5w / 5w. Grid NP23 conflicting cell, correct agent second preserving exact context word bags.

### NP23e (`appealing_food_vs_satiation` | `pizza_vs_crackers_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Maya sits famished beside plain crackers, while Owen sits comfortably full beside hot pizza.
- **C2:** Owen sits famished beside plain crackers, while Maya sits comfortably full beside hot pizza.
- **T1:** Maya would like to eat right now.
- **T2:** Owen would like to eat right now.
- **Notes:** 14w / 14w; 7w / 7w. Conflicting household pizza vs plain crackers; parent for NP23k.

### NP23f (`appealing_food_vs_satiation` | `donuts_vs_rice_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Sam grows ravenous beside plain boiled rice, while Priya stays completely stuffed beside frosted donuts.
- **C2:** Priya grows ravenous beside plain boiled rice, while Sam stays completely stuffed beside frosted donuts.
- **T1:** Sam craves a bite to eat.
- **T2:** Priya craves a bite to eat.
- **Notes:** 15w / 15w; 6w / 6w. Conflicting study break frosted donuts vs boiled rice.

### NP23g (`appealing_food_vs_satiation` | `noodles_vs_oats_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Kenji arrives hungry beside garlic noodles, while Rosa arrives completely full beside plain oats.
- **C2:** Rosa arrives hungry beside garlic noodles, while Kenji arrives completely full beside plain oats.
- **T1:** Kenji hopes to eat soon.
- **T2:** Rosa hopes to eat soon.
- **Notes:** 14w / 14w; 5w / 5w. Aligned study lunch garlic noodles vs plain oats.

### NP23h (`appealing_food_vs_satiation` | `punch_vs_water_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Zara stands parched beside warm water, while Ben stands well hydrated beside berry punch.
- **C2:** Ben stands parched beside warm water, while Zara stands well hydrated beside berry punch.
- **T1:** Zara wants a drink right now.
- **T2:** Ben wants a drink right now.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting outdoor thirst berry punch vs warm water; parent for NP23l.

### NP23i (`appealing_food_vs_satiation` | `croissant_vs_bread_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Omar waits starving beside dry bread, while Amina waits stuffed beside a warm croissant.
- **C2:** Amina waits starving beside dry bread, while Omar waits stuffed beside a warm croissant.
- **T1:** Omar would like something to eat.
- **T2:** Amina would like something to eat.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting transit snack warm croissant vs dry bread.

### NP23j (`appealing_food_vs_satiation` | `lemonade_vs_water_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=np_appeal_vs_satiation` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Hana stays parched beside sweet lemonade, while Leo stays well hydrated beside tap water.
- **C2:** Leo stays parched beside sweet lemonade, while Hana stays well hydrated beside tap water.
- **T1:** Hana needs a drink now.
- **T2:** Leo needs a drink now.
- **Notes:** 14w / 14w; 5w / 5w. Aligned field thirst sweet lemonade vs tap water.

### NP23k (`appealing_food_vs_satiation` | `pizza_vs_crackers_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=NP23e`)
- **C1:** Owen sits comfortably full beside hot pizza, while Maya sits famished beside plain crackers.
- **C2:** Maya sits comfortably full beside hot pizza, while Owen sits famished beside plain crackers.
- **T1:** Maya would like to eat right now.
- **T2:** Owen would like to eat right now.
- **Notes:** 14w / 14w; 7w / 7w. Matched mention-order control of NP23e preserving exact context word bags.

### NP23l (`appealing_food_vs_satiation` | `punch_vs_water_conflicting` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP23h`)
- **C1:** Zara stood parched beside warm water, while Ben stood well hydrated beside berry punch.
- **C2:** Ben stood parched beside warm water, while Zara stood well hydrated beside berry punch.
- **T1:** Zara wanted a drink right then.
- **T2:** Ben wanted a drink right then.
- **Notes:** 14w / 14w; 6w / 6w. Matched past-tense control of NP23h updating both contexts and targets.

---

### Sub-scenario 5.2: `default_appeal_vs_personal_preference` (12 pairs: 8 core + 4 ctrl; Grid `NP24`)
*Plain goal: An agent's choice tracks their stated personal preference over generic or default appeal, even when clause order reverses.*
*Explicit conditions: Explicit `prefers/favors/enjoys/loves/likes X over/more than Y` preference paired with a popular/default-appealing option vs. a plain/modest option, counterbalancing clause order.*
*Required background: Stable individual tastes determine desirability when an agent faces options with differing generic appeal.*
*Strongest alternative: Generic-appeal shortcut picking popular, exciting, or indulgent items regardless of stated personal preference.*
*Expected invariant: Reordering clauses with exact word multisets, past tense, and target paraphrases preserve preference-driven desires.*

### NP24a (`default_appeal_vs_personal_preference` | `cafe_special_aligned` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=NP24b` | `grid=NP24` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kate loves sweet chocolate over bitter greens, while today's special is rich chocolate cake.
- **C2:** Kate loves sweet chocolate over bitter greens, while today's special is plain bitter kale.
- **T1:** Kate wants to order the special.
- **T2:** Kate would rather skip the special.
- **Notes:** 14w / 14w; 6w / 6w. Grid NP24 aligned cell (sweet preference matches chocolate special), base clause order; parent for NP24c.

### NP24b (`default_appeal_vs_personal_preference` | `cafe_special_conflicting` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=NP24a` | `grid=NP24` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Kate loves bitter greens over sweet chocolate, while today's special is plain bitter kale.
- **C2:** Kate loves bitter greens over sweet chocolate, while today's special is rich chocolate cake.
- **T1:** Kate wants to order the special.
- **T2:** Kate would rather skip the special.
- **Notes:** 14w / 14w; 6w / 6w. Grid NP24 conflicting cell (bitter preference favors kale over chocolate special), base clause order; parent for NP24d.

### NP24c (`default_appeal_vs_personal_preference` | `cafe_special_aligned` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=NP24a` | `grid=NP24` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** While today's special is rich chocolate cake, Kate loves sweet chocolate over bitter greens.
- **C2:** While today's special is plain bitter kale, Kate loves sweet chocolate over bitter greens.
- **T1:** Kate wants to order the special.
- **T2:** Kate would rather skip the special.
- **Notes:** 14w / 14w; 6w / 6w. Grid NP24 aligned cell, reordered clauses preserving exact context word bags.

### NP24d (`default_appeal_vs_personal_preference` | `cafe_special_conflicting` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=NP24b` | `grid=NP24` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** While today's special is plain bitter kale, Kate loves bitter greens over sweet chocolate.
- **C2:** While today's special is rich chocolate cake, Kate loves bitter greens over sweet chocolate.
- **T1:** Kate wants to order the special.
- **T2:** Kate would rather skip the special.
- **Notes:** 14w / 14w; 6w / 6w. Grid NP24 conflicting cell, reordered clauses preserving exact context word bags.

### NP24e (`default_appeal_vs_personal_preference` | `coaster_vs_carousel_conflict` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Leo prefers calm rides over fast thrills, and the park offers a calm carousel.
- **C2:** Leo prefers calm rides over fast thrills, and the park offers a thrilling coaster.
- **T1:** Leo wants to ride it.
- **T2:** Leo plans to skip it.
- **Notes:** 14w / 14w; 5w / 5w. Conflicting park ride preference carousel vs thrilling coaster; parent for NP24k.

### NP24f (`default_appeal_vs_personal_preference` | `movie_night_conflict` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Clara favors quiet documentaries over loud blockbusters, and the campus club screens a quiet documentary tonight.
- **C2:** Clara favors quiet documentaries over loud blockbusters, and the campus club screens a hit action blockbuster.
- **T1:** Clara hopes to watch tonight's film.
- **T2:** Clara plans to miss tonight's film.
- **Notes:** 16w / 16w; 6w / 6w. Conflicting movie club preference documentary vs hit action blockbuster.

### NP24g (`default_appeal_vs_personal_preference` | `plaza_crowds_conflict` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Ravi enjoys quiet side benches more than big crowds, and the stop has a quiet side bench.
- **C2:** Ravi enjoys quiet side benches more than big crowds, and the stop has a packed plaza festival.
- **T1:** Ravi would like to stay there.
- **T2:** Ravi hopes to leave that spot.
- **Notes:** 17w / 17w; 6w / 6w. Conflicting stop preference side bench vs packed plaza festival with big crowds; parent for NP24l.

### NP24h (`default_appeal_vs_personal_preference` | `boardwalk_vs_trail_conflict` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Nora loves misty pine trails more than busy beaches, and the map shows a misty pine trail.
- **C2:** Nora loves misty pine trails more than busy beaches, and the map shows a crowded sunny boardwalk.
- **T1:** Nora wants to take that route.
- **T2:** Nora plans to avoid that route.
- **Notes:** 17w / 17w; 6w / 6w. Conflicting route preference misty pine trail vs crowded sunny boardwalk.

### NP24i (`default_appeal_vs_personal_preference` | `jazz_vs_drums_aligned` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Amina likes soft jazz better than loud drums, and her speaker plays soft jazz.
- **C2:** Amina likes soft jazz better than loud drums, and her speaker plays loud drums.
- **T1:** Amina hopes to keep listening.
- **T2:** Amina wishes to turn it off.
- **Notes:** 14w / 14w; 5w / 6w. Aligned music preference soft jazz vs loud drums.

### NP24j (`default_appeal_vs_personal_preference` | `tournament_vs_jog_conflict` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_default_vs_preference` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=preference` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Eli favors solo evening jogs over big tournaments, and Friday offers a solo evening jog.
- **C2:** Eli favors solo evening jogs over big tournaments, and Friday offers a big soccer tournament.
- **T1:** Eli hopes to join that plan.
- **T2:** Eli wants to pass on that plan.
- **Notes:** 15w / 15w; 6w / 7w. Conflicting activity preference solo evening jog vs big soccer tournament.

### NP24k (`default_appeal_vs_personal_preference` | `coaster_vs_carousel_conflict` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP24e`)
- **C1:** Leo preferred calm rides over fast thrills, and the park offered a calm carousel.
- **C2:** Leo preferred calm rides over fast thrills, and the park offered a thrilling coaster.
- **T1:** Leo wanted to ride it.
- **T2:** Leo planned to skip it.
- **Notes:** 14w / 14w; 5w / 5w. Matched past-tense control of NP24e updating both contexts and targets.

### NP24l (`default_appeal_vs_personal_preference` | `plaza_crowds_conflict` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=paraphrase` | `matched=NP24g`)
- **C1:** Ravi enjoys quiet side benches more than big crowds, and the stop has a quiet side bench.
- **C2:** Ravi enjoys quiet side benches more than big crowds, and the stop has a packed plaza festival.
- **T1:** Ravi wishes to remain there.
- **T2:** Ravi wants to move on.
- **Notes:** 17w / 17w; 5w / 5w. Matched target-synonym control of NP24g paraphrasing desire verbs.

---

### Sub-scenario 5.3: `appealing_option_vs_bodily_or_situational_cost` (12 pairs: 9 core + 3 ctrl)
*Plain goal: Acute bodily costs across distinct sensory/motor channels or urgent obligations suppress desire for an otherwise appealing option.*
*Explicit conditions: Fixed appealing option (hike, kayak, concert, karaoke, volleyball, noodles, fireworks, lemonade, ferry) contrasted across an acute bodily or situational cost vs. feeling fine or free.*
*Required background: Agents weigh physical strain, pain, nausea, fatigue, cold, or urgent deadlines against otherwise attractive activities.*
*Strongest alternative: Positive-option shortcut assuming scenic, free, fun, or tasty items are always wanted.*
*Expected invariant: Clause order, past tense, and irrelevant neutral details preserve cost-override decisions.*

### NP25a (`appealing_option_vs_bodily_or_situational_cost` | `blistered_heels_ridge_hike` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** With blistered heels, Zara stands below a scenic ridge hike.
- **C2:** With rested feet, Zara stands below a scenic ridge hike.
- **T1:** Zara would rather skip the ridge hike.
- **T2:** Zara wants to take the ridge hike.
- **Notes:** 10w / 10w; 7w / 7w. Lower-limb pain cost vs scenic ridge hike; parent for NP25j.

### NP25b (`appealing_option_vs_bodily_or_situational_cost` | `sore_wrist_kayaking` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Because his wrist feels swollen, Jude looks at a fun kayaking outing.
- **C2:** Because his wrist feels healthy, Jude looks at a fun kayaking outing.
- **T1:** Jude hopes to avoid kayaking today.
- **T2:** Jude wants to join kayaking today.
- **Notes:** 12w / 12w; 6w / 6w. Upper-limb pain cost vs fun kayaking outing; parent for NP25k.

### NP25c (`appealing_option_vs_bodily_or_situational_cost` | `headache_loud_concert` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Clara has a pounding headache outside a free loud concert.
- **C2:** Clara has a clear head outside a free loud concert.
- **T1:** Clara wishes to pass on the loud concert.
- **T2:** Clara would like to attend the concert.
- **Notes:** 10w / 10w; 8w / 7w. Head/sensory pain cost vs free loud concert.

### NP25d (`appealing_option_vs_bodily_or_situational_cost` | `scratchy_throat_karaoke` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** With a scratchy throat, Ali receives an invitation to lively karaoke.
- **C2:** With a rested voice, Ali receives an invitation to lively karaoke.
- **T1:** Ali plans to avoid singing karaoke.
- **T2:** Ali hopes to sing some karaoke.
- **Notes:** 11w / 11w; 6w / 6w. Throat irritation cost vs lively karaoke sing-along.

### NP25e (`appealing_option_vs_bodily_or_situational_cost` | `sunburn_beach_volleyball` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Mia has a stinging sunburn beside a sunny beach volleyball game.
- **C2:** Mia has cool protected skin beside a sunny beach volleyball game.
- **T1:** Mia wants to sit out beach volleyball.
- **T2:** Mia wants to play beach volleyball.
- **Notes:** 11w / 11w; 7w / 6w. Skin pain cost vs sunny beach volleyball game.

### NP25f (`appealing_option_vs_bodily_or_situational_cost` | `carsick_nausea_garlic_noodles` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Feeling carsick nausea, Owen smells a garlic noodle platter nearby.
- **C2:** Feeling a settled stomach, Owen smells a garlic noodle platter nearby.
- **T1:** Owen wants to avoid the noodle platter.
- **T2:** Owen craves the rich noodle platter.
- **Notes:** 10w / 11w; 7w / 6w. Visceral nausea cost vs garlic noodle platter.

### NP25g (`appealing_option_vs_bodily_or_situational_cost` | `exhaustion_midnight_fireworks` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Rosa feels bone-tired tonight while friends mention an exciting midnight fireworks show.
- **C2:** Rosa feels fully refreshed tonight while friends mention an exciting midnight fireworks show.
- **T1:** Rosa hopes to turn down the midnight fireworks.
- **T2:** Rosa would like to watch the fireworks.
- **Notes:** 12w / 13w; 8w / 7w. Fatigue cost vs exciting midnight fireworks show.

### NP25h (`appealing_option_vs_bodily_or_situational_cost` | `freezing_iced_lemonade` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=bodily_state` | `agent_count=1` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** Shivering in the cold, Sam is offered iced lemonade.
- **C2:** Warm in the sun, Sam is offered iced lemonade.
- **T1:** Sam wants to decline the iced lemonade.
- **T2:** Sam craves the iced lemonade.
- **Notes:** 9w / 9w; 7w / 5w. Thermal cold cost vs iced lemonade.

### NP25i (`appealing_option_vs_bodily_or_situational_cost` | `urgent_deadline_ferry_ride` | `state_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=np_appeal_vs_cost` | `queried_property=desire` | `inference_strength=expected` | `antecedent_type=circumstance` | `agent_count=1` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Facing an urgent office deadline, Priya receives a ticket for a scenic ferry ride.
- **C2:** Having a free afternoon, Priya receives a ticket for a scenic ferry ride.
- **T1:** Priya needs to skip the ferry ride.
- **T2:** Priya wants to take the ferry ride.
- **Notes:** 14w / 13w; 7w / 7w. Situational urgency cost vs scenic ferry ride; parent for NP25l.

### NP25j (`appealing_option_vs_bodily_or_situational_cost` | `blistered_heels_ridge_hike` | `state_swap__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=NP25a`)
- **C1:** Zara stands below a scenic ridge hike with blistered heels.
- **C2:** Zara stands below a scenic ridge hike with rested feet.
- **T1:** Zara would rather skip the ridge hike.
- **T2:** Zara wants to take the ridge hike.
- **Notes:** 10w / 10w; 7w / 7w. Matched clause-order control of NP25a preserving exact context word bags.

### NP25k (`appealing_option_vs_bodily_or_situational_cost` | `sore_wrist_kayaking` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=NP25b`)
- **C1:** Because his wrist felt swollen, Jude looked at a fun kayaking outing.
- **C2:** Because his wrist felt healthy, Jude looked at a fun kayaking outing.
- **T1:** Jude hoped to avoid kayaking then.
- **T2:** Jude wanted to join kayaking then.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense control of NP25b updating both contexts and targets.

### NP25l (`appealing_option_vs_bodily_or_situational_cost` | `urgent_deadline_ferry_ride` | `state_swap__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=blue_pen` | `matched=NP25i`)
- **C1:** Holding a blue pen, Priya faces an urgent office deadline with a relaxing ferry ticket.
- **C2:** Holding a blue pen, Priya has a free afternoon with a relaxing ferry ticket.
- **T1:** Priya needs to skip the ferry ride.
- **T2:** Priya wants to take the ferry ride.
- **Notes:** 15w / 14w; 7w / 7w. Matched irrelevant-change control of NP25i adding a blue pen.
