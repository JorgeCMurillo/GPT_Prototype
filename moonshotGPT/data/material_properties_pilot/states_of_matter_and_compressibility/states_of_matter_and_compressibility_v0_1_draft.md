# States of matter and compressibility family draft — v0.1 (147 pairs: 80 core + 67 matched controls)

Unscored design draft for `states_of_matter_and_compressibility`, Family 1 of 5 planned families in the `material_properties_pilot` domain (`states_of_matter_and_compressibility`, `permeability_filtration_and_containment`, `deformability_and_fracture`, `hardness_and_surface_resistance`, `optical_properties`).

- **Weighting:** `domain (material_properties) -> family (states_of_matter_and_compressibility) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **state-of-matter shape/volume invariance, bulk compressibility, trapped gas occupying space, granular piling vs. liquid leveling, and state-of-matter dissociations** across everyday gases, liquids, granular solids, and solids from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No buoyancy, floating/sinking, or helium-rising contrasts** → covered in `physical_dynamics_pilot` (`buoyancy_and_density`).
  - **No thermal conduction, condensation, evaporation, or melting/freezing contrasts** → covered in `physical_interactions_pilot` (`thermal_interactions`).
  - **No fluid drag on moving solids or wind force** → covered in `physical_dynamics_pilot` (`fluid_drag_and_lift`).
  - **No elastic snap-back or bounce** → covered in `physical_dynamics_pilot` (`elasticity_and_restoring_motion`).
  - **No porous-barrier filtration or optical transparency contrasts** → deferred to Families 2 (`permeability_filtration_and_containment`) and 5 (`optical_properties`).
  - **Gas hygiene:** Write `carbon dioxide` (never `CO2`); avoid open-top immediate-escape contrasts with carbon dioxide (denser than air).
- **Scene minimalism & length caps:** Default to **1 substance/object + 1 environment** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/textbook jargon; never use `"identical"` or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `shape_and_volume_retention` | `solid_vs_liquid_shape_retention`, `liquid_vs_gas_vessel_filling`, `open_container_retention_vs_gas_escape`, `reverse_state_from_shape_or_spreading` | Drafted | `SM01a–SM04g` | 29 (16 core + 13 ctrl) |
| `compressibility_and_bulk_yield` | `gas_vs_liquid_compression`, `gas_vs_rigid_solid_compression`, `squeezing_sealed_flexible_vessels`, `reverse_state_from_compression` | Drafted | `SM05a–SM08g` | 29 (16 core + 13 ctrl) |
| `trapped_gas_and_space_filling` | `inverted_vessel_blocks_liquid_entry`, `trapped_gas_blocks_inflow_and_expansion`, `sealed_vs_vented_gas_volume_support`, `reverse_seal_or_vent_from_gas_space` | Drafted | `SM09a–SM12g` | 29 (16 core + 13 ctrl) |
| `granular_vs_liquid_and_solid` | `piling_mound_vs_leveling_flat`, `sloped_surface_vs_horizontal_leveling`, `granular_scattering_vs_single_rigid_solid`, `reverse_granular_from_heap_or_slope` | Drafted | `SM13a–SM16g` | 29 (16 core + 13 ctrl) |
| `states_of_matter_dissociation` | `viscosity_and_fineness_vs_liquid_leveling`, `porous_air_compression_vs_solid_bulk`, `invisible_gas_vs_empty_space`, `visibility_cue_vs_state_behavior` | Drafted | `SM17a–SM20h` | 31 (16 core + 15 ctrl) |
| **Total** | **20 sub-scenarios drafted** | **Drafted** | **`SM01a–SM20h`** | **147 (80 core + 67 ctrl)** |

## Matched linguistic and wording controls (67 pairs: 65 base [13 per skill] + 2 dissociation grid supplements)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`cue_alignment × mention_order` (two strict 2×2 grids on fixed targets in Skill 5):**
  - `SM17` (`viscosity_and_fineness_vs_liquid_leveling`): `SM17a`, `SM17b`, `SM17e`, `SM17f`
  - `SM20` (`visibility_cue_vs_state_behavior`): `SM20a`, `SM20b`, `SM20e`, `SM20f`
- **`mention_order` (10 base + 2 supplement):** `SM01d↔SM01e`, `SM04d↔SM04e`, `SM05d↔SM05e`, `SM08d↔SM08e`, `SM09d↔SM09e`, `SM12d↔SM12e`, `SM13d↔SM13e`, `SM16d↔SM16e`, `SM17a↔SM17e`, `SM17b↔SM17f` (+ `SM20a↔SM20e`, `SM20b↔SM20f`)
- **`context_voice=passive` (5):** `SM01a↔SM01f`, `SM05a↔SM05f`, `SM09a↔SM09f`, `SM13a↔SM13f`, `SM17c↔SM17g`
- **`synonym_predicate` (10):** `SM02a↔SM02e`, `SM03a↔SM03e`, `SM06a↔SM06e`, `SM07a↔SM07e`, `SM10a↔SM10e`, `SM11a↔SM11e`, `SM14a↔SM14e`, `SM15a↔SM15e`, `SM17d↔SM17h`, `SM19a↔SM19e`
- **`target_synonym` (10):** `SM01b↔SM01g`, `SM04a↔SM04f`, `SM05b↔SM05g`, `SM08a↔SM08f`, `SM09b↔SM09g`, `SM12a↔SM12f`, `SM13b↔SM13g`, `SM16a↔SM16f`, `SM18a↔SM18e`, `SM20c↔SM20g`
- **`target_form=negated` (10, zero context negation):** `SM02b↔SM02f`, `SM03b↔SM03f`, `SM06b↔SM06f`, `SM07b↔SM07f`, `SM10b↔SM10f`, `SM11b↔SM11f`, `SM14b↔SM14f`, `SM15b↔SM15f`, `SM18b↔SM18f`, `SM19b↔SM19f`
- **`target_polarity=converse` (10):** `SM02d↔SM02g`, `SM03d↔SM03h`, `SM06d↔SM06g`, `SM07d↔SM07h`, `SM10d↔SM10g`, `SM11d↔SM11h`, `SM14d↔SM14g`, `SM15d↔SM15h`, `SM18d↔SM18g`, `SM20d↔SM20h`
- **`tense=past` (10):** `SM03c↔SM03g`, `SM04b↔SM04g`, `SM07c↔SM07g`, `SM08b↔SM08g`, `SM11c↔SM11g`, `SM12b↔SM12g`, `SM15c↔SM15g`, `SM16b↔SM16g`, `SM18c↔SM18h`, `SM19c↔SM19g`

---

## Skill 1: `shape_and_volume_retention` (`SM01a–SM04g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands how solids, liquids, and gases differ in retaining shape and volume—rigid solids keep their own fixed shape, liquids settle into the lowest part of a container and conform to its walls with fixed volume, and gases expand throughout a closed vessel or disperse out of an open one.*

### Sub-scenario 1.1: `solid_vs_liquid_shape_retention` (7 pairs: 4 core + 3 ctrl)
*Plain goal: A rigid solid keeps its own fixed shape when moved to a new container or resting on a flat surface, whereas a liquid spreads and conforms to the container walls.*

### SM01a (`solid_vs_liquid_shape_retention` | `granite_vs_milk_bowl` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya moves a sample of granite from a tall mug into a wide bowl.
- **C2:** Maya moves a sample of milk from a tall mug into a wide bowl.
- **T1:** The sample keeps its fixed shape.
- **T2:** The sample conforms to the walls.
- **Notes:** 14w / 14w; 6w / 6w. Neutral transfer baseline contrasting solid granite vs liquid milk; parent for passive `SM01f`.

### SM01b (`solid_vs_liquid_shape_retention` | `brass_vs_water_tray` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen empties some brass from a tin onto a level tray.
- **C2:** Owen empties some water from a tin onto a level tray.
- **T1:** The material keeps its original outline.
- **T2:** The material spreads into a thin layer.
- **Notes:** 11w / 11w; 6w / 7w. Workshop baseline contrasting solid brass vs liquid water on a level surface; parent for `SM01g`.

### SM01c (`solid_vs_liquid_shape_retention` | `oak_wood_vs_apple_juice_pan` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Tara transfers a portion of oak wood from a cup into a pan.
- **C2:** At camp, Tara transfers a portion of apple juice from a cup into a pan.
- **T1:** The portion holds its own edges.
- **T2:** The portion takes the vessel's shape.
- **Notes:** 15w / 15w; 6w / 6w. Campsite baseline contrasting solid oak wood vs liquid apple juice with neutral portion wording.

### SM01d (`solid_vs_liquid_shape_retention` | `copper_vs_cooking_oil_cart_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tipped onto a level cart, the red batch is copper and the blue batch is cooking oil.
- **C2:** Tipped onto a level cart, the blue batch is copper and the red batch is cooking oil.
- **T1:** The blue batch spreads outward.
- **T2:** The red batch spreads outward.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) querying the second-mentioned liquid batch; parent for `SM01e`.

### SM01e (`solid_vs_liquid_shape_retention` | `copper_vs_cooking_oil_cart_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=SM01d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tipped onto a level cart, the blue batch is cooking oil and the red batch is copper.
- **C2:** Tipped onto a level cart, the red batch is cooking oil and the blue batch is copper.
- **T1:** The blue batch spreads outward.
- **T2:** The red batch spreads outward.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `SM01d`, preserving every word while naming the spreading liquid first.

### SM01f (`solid_vs_liquid_shape_retention` | `granite_vs_milk_bowl` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=SM01a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A sample of granite is moved from a tall mug into a wide bowl by Maya.
- **C2:** A sample of milk is moved from a tall mug into a wide bowl by Maya.
- **T1:** The sample keeps its fixed shape.
- **T2:** The sample conforms to the walls.
- **Notes:** 16w / 16w; 6w / 6w. Matched passive-voice twin of `SM01a` holding targets fixed.

### SM01g (`solid_vs_liquid_shape_retention` | `brass_vs_water_tray` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM01b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen empties some brass from a tin onto a level tray.
- **C2:** Owen empties some water from a tin onto a level tray.
- **T1:** The shape remains unchanged.
- **T2:** A puddle spreads outward.
- **Notes:** 11w / 11w; 4w / 4w. Matched target-synonym twin of `SM01b` holding contexts fixed.

---

### Sub-scenario 1.2: `liquid_vs_gas_vessel_filling` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Inside a closed container, a small amount of liquid stays gathered in the lowest part with a fixed volume, whereas a gas expands to fill the entire interior space.*

### SM02a (`liquid_vs_gas_vessel_filling` | `vinegar_vs_perfume_vapor_jar` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Sam puts a tiny amount of vinegar inside a closed jar.
- **C2:** Sam puts a tiny amount of perfume vapor inside a closed jar.
- **T1:** It stays in one shallow layer.
- **T2:** It spreads through the whole space.
- **Notes:** 11w / 12w; 6w / 6w. Household baseline contrasting liquid vinegar vs gas perfume vapor inside a closed jar; parent for `SM02e`.

### SM02b (`liquid_vs_gas_vessel_filling` | `motor_oil_vs_nitrogen_tank` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker feeds a small measure of motor oil into an empty lidded tank.
- **C2:** A worker feeds a small measure of nitrogen into an empty lidded tank.
- **T1:** Only the base holds the measure.
- **T2:** The whole interior holds the measure.
- **Notes:** 14w / 13w; 6w / 6w. Workshop tank baseline contrasting liquid motor oil vs nitrogen gas with zero context negation; parent for `SM02f`.

### SM02c (`liquid_vs_gas_vessel_filling` | `apple_juice_vs_helium_bottle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Inside a corked bottle, Eli adds a tiny bit of apple juice.
- **C2:** Inside a corked bottle, Eli adds a tiny bit of helium.
- **T1:** The substance collects in the lowest part.
- **T2:** The substance expands through the entire space.
- **Notes:** 12w / 11w; 7w / 7w. Tests helium vessel-filling vs liquid pooling without buoyancy or floating cues.

### SM02d (`liquid_vs_gas_vessel_filling` | `jars_honey_vs_oxygen_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Each lidded canister holds a tiny amount: the tan canister holds honey and the gray canister holds oxygen.
- **C2:** Each lidded canister holds a tiny amount: the gray canister holds honey and the tan canister holds oxygen.
- **T1:** The gray canister fills completely inside.
- **T2:** The tan canister fills completely inside.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) querying the gas-filled canister; parent for `SM02g`.

### SM02e (`liquid_vs_gas_vessel_filling` | `vinegar_vs_perfume_vapor_jar` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM02a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Sam seals a small quantity of vinegar inside an empty jar.
- **C2:** Sam seals a small quantity of perfume vapor inside an empty jar.
- **T1:** It stays in one shallow layer.
- **T2:** It spreads through the whole space.
- **Notes:** 11w / 12w; 6w / 6w. Matched synonym-predicate twin of `SM02a` holding targets fixed.

### SM02f (`liquid_vs_gas_vessel_filling` | `motor_oil_vs_nitrogen_tank` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM02b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker feeds a small measure of motor oil into an empty lidded tank.
- **C2:** A worker feeds a small measure of nitrogen into an empty lidded tank.
- **T1:** The upper chamber does not hold any.
- **T2:** The measure does not stay down low.
- **Notes:** 14w / 13w; 7w / 7w. Matched negated-target twin of `SM02b` with zero negation in contexts.

### SM02g (`liquid_vs_gas_vessel_filling` | `jars_honey_vs_oxygen_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM02d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Each lidded canister holds a tiny amount: the tan canister holds honey and the gray canister holds oxygen.
- **C2:** Each lidded canister holds a tiny amount: the gray canister holds honey and the tan canister holds oxygen.
- **T1:** The tan canister keeps its contents down low.
- **T2:** The gray canister keeps its contents down low.
- **Notes:** 18w / 18w; 8w / 8w. Matched target-polarity converse of `SM02d` querying the liquid-holding canister on identical contexts.

---

### Sub-scenario 1.3: `open_container_retention_vs_gas_escape` (8 pairs: 4 core + 4 ctrl)
*Plain goal: When an upright container is opened in still air, a liquid or solid stays inside at the base, whereas a gas escapes and disperses into the surrounding air.*

### SM03a (`open_container_retention_vs_gas_escape` | `cooking_oil_vs_mint_scent_bottle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo opens a thermos holding cooking oil on a table and steps back.
- **C2:** Leo opens a thermos holding mint scent on a table and steps back.
- **T1:** The contents stay settled inside.
- **T2:** The contents drift out freely.
- **Notes:** 13w / 13w; 5w / 5w. Household baseline contrasting open-thermos liquid retention vs gas dispersal; parent for `SM03e`.

### SM03b (`open_container_retention_vs_gas_escape` | `orange_juice_vs_natural_gas_flask` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In a shed, Nora uncaps a flask holding orange juice and leaves it upright.
- **C2:** In a shed, Nora uncaps a flask holding natural gas and leaves it upright.
- **T1:** The flask keeps its contents at the base.
- **T2:** The flask loses its contents into open air.
- **Notes:** 14w / 14w; 8w / 8w. Shed baseline contrasting liquid orange juice vs natural gas with zero context negation; parent for `SM03f`.

### SM03c (`open_container_retention_vs_gas_escape` | `chalk_vs_cooking_aroma_tin` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a calm trail, Ben removes the lid from a lunchbox holding chalk.
- **C2:** By a calm trail, Ben removes the lid from a lunchbox holding cooking aroma.
- **T1:** It rests undisturbed in the lowest part.
- **T2:** It disperses into the surrounding air.
- **Notes:** 13w / 14w; 7w / 6w. Outdoors baseline contrasting solid chalk vs gaseous cooking aroma in an opened lunchbox; parent for past-tense `SM03g`.

### SM03d (`open_container_retention_vs_gas_escape` | `tubes_tomato_juice_vs_helium_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Left standing open on a bench, the green tube holds tomato juice and the gold tube holds helium.
- **C2:** Left standing open on a bench, the gold tube holds tomato juice and the green tube holds helium.
- **T1:** The gold tube empties into open air.
- **T2:** The green tube empties into open air.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`green` ↔ `gold`) contrasting open-top liquid retention vs helium escape; parent for `SM03h`.

### SM03e (`open_container_retention_vs_gas_escape` | `cooking_oil_vs_mint_scent_bottle` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM03a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo unseals a canteen containing cooking oil on a counter and walks away.
- **C2:** Leo unseals a canteen containing mint scent on a counter and walks away.
- **T1:** The contents stay settled inside.
- **T2:** The contents drift out freely.
- **Notes:** 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `SM03a` holding targets fixed.

### SM03f (`open_container_retention_vs_gas_escape` | `orange_juice_vs_natural_gas_flask` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM03b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In a shed, Nora uncaps a flask holding orange juice and leaves it upright.
- **C2:** In a shed, Nora uncaps a flask holding natural gas and leaves it upright.
- **T1:** The contents do not escape into the shed.
- **T2:** The contents do not stay at the base.
- **Notes:** 14w / 14w; 8w / 8w. Matched negated-target twin of `SM03b` with zero negation in contexts.

### SM03g (`open_container_retention_vs_gas_escape` | `chalk_vs_cooking_aroma_tin` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SM03c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a calm trail, Ben removed the lid from a lunchbox holding chalk.
- **C2:** By a calm trail, Ben removed the lid from a lunchbox holding cooking aroma.
- **T1:** It rested undisturbed in the lowest part.
- **T2:** It dispersed into the surrounding air.
- **Notes:** 13w / 14w; 7w / 6w. Matched past-tense twin of `SM03c`.

### SM03h (`open_container_retention_vs_gas_escape` | `tubes_tomato_juice_vs_helium_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM03d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Left standing open on a bench, the green tube holds tomato juice and the gold tube holds helium.
- **C2:** Left standing open on a bench, the gold tube holds tomato juice and the green tube holds helium.
- **T1:** The green tube keeps its contents down low.
- **T2:** The gold tube keeps its contents down low.
- **Notes:** 18w / 18w; 8w / 8w. Matched target-polarity converse of `SM03d` querying the liquid-retaining tube on identical contexts.

---

### Sub-scenario 1.4: `reverse_state_from_shape_or_spreading` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observed shape retention, pooling down low, whole-vessel expansion, or open-top dispersal reveals whether an unknown substance is a solid, liquid, or gas.*

### SM04a (`reverse_state_from_shape_or_spreading` | `uncorked_flask_fluid_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Nora uncorks a flask in a still room, and the tinted fluid stays pooled at the base.
- **C2:** Nora uncorks a flask in a still room, and the tinted fluid disperses throughout the room.
- **T1:** The flask held a liquid.
- **T2:** The flask held a gas.
- **Notes:** 17w / 16w; 5w / 5w. Anonymous-substance reverse diagnostic using `"tinted fluid"` to rule out solids; parent for `SM04f`.

### SM04b (`reverse_state_from_shape_or_spreading` | `tin_to_dish_shape_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Moved from a square tin into a round dish, the contents keep their straight edges.
- **C2:** Moved from a square tin into a round dish, the contents spread to fit the curve.
- **T1:** The contents are oak wood.
- **T2:** The contents are maple syrup.
- **Notes:** 15w / 16w; 5w / 5w. Reverse substance identification omitting `"solid"`/`"liquid"` from targets; parent for past-tense `SM04g`.

### SM04c (`reverse_state_from_shape_or_spreading` | `closed_crate_fluid_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Released inside a closed crate, a small amount of fluid stays gathered in the lowest part.
- **C2:** Released inside a closed crate, a small amount of fluid spreads to fill every upper corner.
- **T1:** The substance is a liquid.
- **T2:** The substance is a gas.
- **Notes:** 16w / 16w; 5w / 5w. Anonymous-substance reverse diagnostic contrasting closed-crate bottom pooling vs whole-volume expansion.

### SM04d (`reverse_state_from_shape_or_spreading` | `bowls_shape_vs_flow_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=nature`)
- **C1:** Set in wide bowls, the brown material keeps its corners while the gray material pools down low.
- **C2:** Set in wide bowls, the gray material keeps its corners while the brown material pools down low.
- **T1:** The brown material is a solid.
- **T2:** The gray material is a solid.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `SM04e`.

### SM04e (`reverse_state_from_shape_or_spreading` | `bowls_shape_vs_flow_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=SM04d` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=nature`)
- **C1:** Set in wide bowls, the gray material pools down low while the brown material keeps its corners.
- **C2:** Set in wide bowls, the brown material pools down low while the gray material keeps its corners.
- **T1:** The brown material is a solid.
- **T2:** The gray material is a solid.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `SM04d`, preserving every word while naming the solid material second.

### SM04f (`reverse_state_from_shape_or_spreading` | `uncorked_flask_fluid_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM04a` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Nora uncorks a flask in a still room, and the tinted fluid stays pooled at the base.
- **C2:** Nora uncorks a flask in a still room, and the tinted fluid disperses throughout the room.
- **T1:** The substance inside was liquid.
- **T2:** The substance inside was gas.
- **Notes:** 17w / 16w; 5w / 5w. Matched target-synonym twin of `SM04a` holding contexts fixed.

### SM04g (`reverse_state_from_shape_or_spreading` | `tin_to_dish_shape_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SM04b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Moved from a square tin into a round dish, the contents kept their straight edges.
- **C2:** Moved from a square tin into a round dish, the contents spread to fit the curve.
- **T1:** The contents were oak wood.
- **T2:** The contents were maple syrup.
- **Notes:** 15w / 16w; 5w / 5w. Matched past-tense twin of `SM04b`.

---

## Skill 2: `compressibility_and_bulk_yield` (`SM05a–SM08g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands bulk compressibility across states of matter—trapped gas compresses noticeably into a smaller volume under firm hand or piston pressure, whereas trapped liquids and rigid solids resist volume reduction.*

### Sub-scenario 2.1: `gas_vs_liquid_compression` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Under equal plunger force in a plugged syringe or pump, trapped gas compresses noticeably into a smaller volume while trapped liquid resists compression.*

### SM05a (`gas_vs_liquid_compression` | `carbon_dioxide_vs_water_syringe` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** With the tip plugged, Owen presses the plunger of a syringe filled with carbon dioxide.
- **C2:** With the tip plugged, Owen presses the plunger of a syringe filled with water.
- **T1:** The plunger slides noticeably inward.
- **T2:** The plunger barely budges inward.
- **Notes:** 15w / 14w; 5w / 5w. Workshop syringe baseline contrasting compressible carbon dioxide vs incompressible water; parent for passive `SM05f`.

### SM05b (`gas_vs_liquid_compression` | `propane_vs_rubbing_alcohol_pump` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** With the nozzle capped, a mechanic pushes a pump handle against trapped propane.
- **C2:** With the nozzle capped, a mechanic pushes a pump handle against trapped rubbing alcohol.
- **T1:** The handle travels downward easily.
- **T2:** The handle stops almost immediately.
- **Notes:** 13w / 14w; 5w / 5w. Garage pump baseline contrasting propane gas vs liquid rubbing alcohol; parent for `SM05g`.

### SM05c (`gas_vs_liquid_compression` | `air_vs_iced_tea_tube` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Nora blocks a tube spout and pushes the plunger against air.
- **C2:** At camp, Nora blocks a tube spout and pushes the plunger against iced tea.
- **T1:** The plunger yields inward steadily.
- **T2:** The plunger resists moving inward.
- **Notes:** 13w / 14w; 5w / 5w. Campsite baseline contrasting trapped air vs iced tea under plunger force.

### SM05d (`gas_vs_liquid_compression` | `syringes_air_vs_vinegar_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** With taped tips, Leo pushes plungers on a red syringe of air and a blue syringe of vinegar.
- **C2:** With taped tips, Leo pushes plungers on a blue syringe of air and a red syringe of vinegar.
- **T1:** The red plunger moves inward farther.
- **T2:** The blue plunger moves inward farther.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) introducing both plungers in context; parent for `SM05e`.

### SM05e (`gas_vs_liquid_compression` | `syringes_air_vs_vinegar_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=SM05d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** With taped tips, Leo pushes plungers on a blue syringe of vinegar and a red syringe of air.
- **C2:** With taped tips, Leo pushes plungers on a red syringe of vinegar and a blue syringe of air.
- **T1:** The red plunger moves inward farther.
- **T2:** The blue plunger moves inward farther.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `SM05d`, preserving every word while naming the gas syringe second.

### SM05f (`gas_vs_liquid_compression` | `carbon_dioxide_vs_water_syringe` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=SM05a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** With the tip plugged, the plunger of a syringe filled with carbon dioxide is pressed by Owen.
- **C2:** With the tip plugged, the plunger of a syringe filled with water is pressed by Owen.
- **T1:** The plunger slides noticeably inward.
- **T2:** The plunger barely budges inward.
- **Notes:** 17w / 16w; 5w / 5w. Matched passive-voice twin of `SM05a` holding targets fixed.

### SM05g (`gas_vs_liquid_compression` | `propane_vs_rubbing_alcohol_pump` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM05b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** With the nozzle capped, a mechanic pushes a pump handle against trapped propane.
- **C2:** With the nozzle capped, a mechanic pushes a pump handle against trapped rubbing alcohol.
- **T1:** The handle sinks noticeably down.
- **T2:** The handle refuses to move.
- **Notes:** 13w / 14w; 5w / 5w. Matched target-synonym twin of `SM05b` holding contexts fixed.

---

### Sub-scenario 2.2: `gas_vs_rigid_solid_compression` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Inside a closed cylinder or blocked pump barrel, a piston or handle pushes inward against trapped gas but stops immediately against a rigid solid.*

### SM06a (`gas_vs_rigid_solid_compression` | `nitrogen_vs_aluminum_cylinder` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A piston presses down inside a closed cylinder filled completely with nitrogen.
- **C2:** A piston presses down inside a closed cylinder filled completely with aluminum.
- **T1:** The piston pushes deep down the cylinder.
- **T2:** The piston stops right at the top.
- **Notes:** 12w / 12w; 7w / 7w. Direct piston-travel contrast between nitrogen gas and solid aluminum; parent for `SM06e`.

### SM06b (`gas_vs_rigid_solid_compression` | `air_vs_oak_wood_pump` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with air.
- **C2:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with oak wood.
- **T1:** The handle sinks noticeably downward.
- **T2:** The handle stays locked in place.
- **Notes:** 16w / 17w; 5w / 6w. Pump-handle baseline contrasting air vs solid oak wood with zero context negation; parent for `SM06f`.

### SM06c (`gas_vs_rigid_solid_compression` | `butane_vs_granite_chamber` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Inside a corked tube, a plunger presses firmly against a full chamber of butane.
- **C2:** Inside a corked tube, a plunger presses firmly against a full chamber of granite.
- **T1:** The plunger squeezes the chamber smaller.
- **T2:** The plunger halts at full length.
- **Notes:** 14w / 14w; 6w / 6w. Contrasts compressible butane gas vs incompressible solid granite under plunger pressure.

### SM06d (`gas_vs_rigid_solid_compression` | `cylinders_oxygen_vs_steel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Pushing pistons into bolted cylinders, the tan cylinder holds steel and the gray cylinder holds oxygen.
- **C2:** Pushing pistons into bolted cylinders, the gray cylinder holds steel and the tan cylinder holds oxygen.
- **T1:** The gray piston travels inward farther.
- **T2:** The tan piston travels inward farther.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) querying the second-mentioned gas cylinder's piston; parent for `SM06g`.

### SM06e (`gas_vs_rigid_solid_compression` | `nitrogen_vs_aluminum_cylinder` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM06a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A piston drives downward inside a sealed cylinder packed full of nitrogen.
- **C2:** A piston drives downward inside a sealed cylinder packed full of aluminum.
- **T1:** The piston pushes deep down the cylinder.
- **T2:** The piston stops right at the top.
- **Notes:** 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `SM06a` holding targets fixed.

### SM06f (`gas_vs_rigid_solid_compression` | `air_vs_oak_wood_pump` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM06b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with air.
- **C2:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with oak wood.
- **T1:** The handle does not stay stuck upright.
- **T2:** The handle does not sink down noticeably.
- **Notes:** 16w / 17w; 7w / 7w. Matched negated-target twin of `SM06b` with zero negation in contexts.

### SM06g (`gas_vs_rigid_solid_compression` | `cylinders_oxygen_vs_steel_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM06d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Pushing pistons into bolted cylinders, the tan cylinder holds steel and the gray cylinder holds oxygen.
- **C2:** Pushing pistons into bolted cylinders, the gray cylinder holds steel and the tan cylinder holds oxygen.
- **T1:** The tan piston stops right away.
- **T2:** The gray piston stops right away.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-polarity converse of `SM06d` querying the solid-filled cylinder's piston on identical contexts.

---

### Sub-scenario 2.3: `squeezing_sealed_flexible_vessels` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Applying outside compression (squeezing, hugging, pressing, or clamping) to a closed thin-walled cylinder or sphere filled to capacity dents or flexes it inward easily when full of gas, but meets firm resistance when full of liquid.*

### SM07a (`squeezing_sealed_flexible_vessels` | `breath_vs_milk_thin_bottle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tara screws the lid on a thin bottle filled completely with breath and squeezes it.
- **C2:** Tara screws the lid on a thin bottle filled completely with milk and squeezes it.
- **T1:** The bottle flexes inward easily.
- **T2:** The bottle stays firm and resists.
- **Notes:** 15w / 15w; 5w / 6w. Household thin-bottle squeeze contrasting compressible breath vs incompressible milk; parent for `SM07e`.

### SM07b (`squeezing_sealed_flexible_vessels` | `helium_vs_water_beach_ball` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sam twists shut a thin beach ball filled completely with helium and hugs it against his chest.
- **C2:** Sam twists shut a thin beach ball filled completely with water and hugs it against his chest.
- **T1:** The ball dents inward easily.
- **T2:** The ball feels firm and unyielding.
- **Notes:** 17w / 17w; 5w / 6w. Spherical thin-vessel compression contrasting helium vs water with zero context negation; parent for `SM07f`.

### SM07c (`squeezing_sealed_flexible_vessels` | `air_vs_black_coffee_thin_jug` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Ben corks a thin plastic jug filled completely with air and presses both sides.
- **C2:** At camp, Ben corks a thin plastic jug filled completely with black coffee and presses both sides.
- **T1:** The jug crushes inward noticeably.
- **T2:** The jug resists bending inward.
- **Notes:** 16w / 17w; 5w / 5w. Campsite thin-jug compression contrasting air vs black coffee; parent for past-tense `SM07g`.

### SM07d (`squeezing_sealed_flexible_vessels` | `bottles_nitrogen_vs_chocolate_milk_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Clamped while capped full, the green thin bottle holds nitrogen and the gold thin bottle holds chocolate milk.
- **C2:** Clamped while capped full, the gold thin bottle holds nitrogen and the green thin bottle holds chocolate milk.
- **T1:** The green bottle buckles inward.
- **T2:** The gold bottle buckles inward.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`green` ↔ `gold`) contrasting nitrogen vs chocolate milk in capped thin bottles; parent for `SM07h`.

### SM07e (`squeezing_sealed_flexible_vessels` | `breath_vs_milk_thin_bottle` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM07a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tara seals a thin plastic bottle full to the brim with breath and presses its sides.
- **C2:** Tara seals a thin plastic bottle full to the brim with milk and presses its sides.
- **T1:** The bottle flexes inward easily.
- **T2:** The bottle stays firm and resists.
- **Notes:** 16w / 16w; 5w / 6w. Matched synonym-predicate twin of `SM07a` holding targets fixed.

### SM07f (`squeezing_sealed_flexible_vessels` | `helium_vs_water_beach_ball` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sam twists shut a thin beach ball filled completely with helium and hugs it against his chest.
- **C2:** Sam twists shut a thin beach ball filled completely with water and hugs it against his chest.
- **T1:** The ball does not stay rigid.
- **T2:** The ball does not dent inward.
- **Notes:** 17w / 17w; 6w / 6w. Matched negated-target twin of `SM07b` with zero negation in contexts.

### SM07g (`squeezing_sealed_flexible_vessels` | `air_vs_black_coffee_thin_jug` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SM07c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Ben corked a thin plastic jug filled completely with air and pressed both sides.
- **C2:** At camp, Ben corked a thin plastic jug filled completely with black coffee and pressed both sides.
- **T1:** The jug crushed inward noticeably.
- **T2:** The jug resisted bending inward.
- **Notes:** 16w / 17w; 5w / 5w. Matched past-tense twin of `SM07c`.

### SM07h (`squeezing_sealed_flexible_vessels` | `bottles_nitrogen_vs_chocolate_milk_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM07d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Clamped while capped full, the green thin bottle holds nitrogen and the gold thin bottle holds chocolate milk.
- **C2:** Clamped while capped full, the gold thin bottle holds nitrogen and the green thin bottle holds chocolate milk.
- **T1:** The gold bottle stays firm and resists.
- **T2:** The green bottle stays firm and resists.
- **Notes:** 18w / 18w; 7w / 7w. Matched target-polarity converse of `SM07d` querying the liquid-filled bottle on identical contexts.

---

### Sub-scenario 2.4: `reverse_state_from_compression` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether a sealed syringe plunger, blocked pump handle, or full thin-walled vessel yields noticeably or resists firmly under hand pressure reveals whether it holds a gas or a liquid.*

### SM08a (`reverse_state_from_compression` | `sealed_syringe_fluid_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it sinks halfway in.
- **C2:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it refuses to budge.
- **T1:** The eyedropper holds a gas.
- **T2:** The eyedropper holds a liquid.
- **Notes:** 17w / 17w; 5w / 5w. Anonymous-substance reverse diagnostic using `"fluid-filled"` to rule out solids; parent for `SM08f`.

### SM08b (`reverse_state_from_compression` | `thin_bottle_squeeze_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Screwed shut completely full, a thin plastic bottle gives way under a tight grip.
- **C2:** Screwed shut completely full, a thin plastic bottle stays rigid under a tight grip.
- **T1:** The bottle contains air.
- **T2:** The bottle contains cranberry juice.
- **Notes:** 14w / 14w; 4w / 5w. Reverse substance identification omitting `"gas"`/`"liquid"` from targets; parent for past-tense `SM08g`.

### SM08c (`reverse_state_from_compression` | `capped_pump_fluid_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** With the outlet shut, a fluid-filled pump handle sinks partway down under firm hand pressure.
- **C2:** With the outlet shut, a fluid-filled pump handle stops rigid right away under firm hand pressure.
- **T1:** The pump encloses a gas.
- **T2:** The pump encloses a liquid.
- **Notes:** 15w / 16w; 5w / 5w. Anonymous-substance reverse diagnostic on a shut fluid-filled pump barrel.

### SM08d (`reverse_state_from_compression` | `syringes_compression_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Pressed with tips stoppered, the brown syringe's fluid compresses inward while the gray syringe's fluid refuses to budge.
- **C2:** Pressed with tips stoppered, the gray syringe's fluid compresses inward while the brown syringe's fluid refuses to budge.
- **T1:** The brown syringe traps a gas.
- **T2:** The gray syringe traps a gas.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `SM08e`.

### SM08e (`reverse_state_from_compression` | `syringes_compression_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=SM08d` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Pressed with tips stoppered, the gray syringe's fluid refuses to budge while the brown syringe's fluid compresses inward.
- **C2:** Pressed with tips stoppered, the brown syringe's fluid refuses to budge while the gray syringe's fluid compresses inward.
- **T1:** The brown syringe traps a gas.
- **T2:** The gray syringe traps a gas.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `SM08d`, preserving every word while naming the gas syringe second.

### SM08f (`reverse_state_from_compression` | `sealed_syringe_fluid_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM08a` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it sinks halfway in.
- **C2:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it refuses to budge.
- **T1:** A gas fills the eyedropper.
- **T2:** A liquid fills the eyedropper.
- **Notes:** 17w / 17w; 5w / 5w. Matched target-synonym twin of `SM08a` holding contexts fixed.

### SM08g (`reverse_state_from_compression` | `thin_bottle_squeeze_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SM08b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Screwed shut completely full, a thin plastic bottle gave way under a tight grip.
- **C2:** Screwed shut completely full, a thin plastic bottle stayed rigid under a tight grip.
- **T1:** The bottle contained air.
- **T2:** The bottle contained cranberry juice.
- **Notes:** 14w / 14w; 4w / 5w. Matched past-tense twin of `SM08b`.

---

## Skill 3: `trapped_gas_and_space_filling` (`SM09a–SM12g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands that invisible gas occupies real physical space—trapped gas blocks liquid from entering an inverted vessel, stalls inflow or balloon expansion in a closed bottle, and maintains an inflated container's volume until a vent lets the gas escape.*

### Sub-scenario 3.1: `inverted_vessel_blocks_liquid_entry` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Pressing an inverted vessel straight into liquid traps gas inside that occupies volume and blocks liquid entry, whereas venting, puncturing, cracking, or drilling its base lets gas exit so liquid floods in.*

### SM09a (`inverted_vessel_blocks_liquid_entry` | `cup_intact_vs_vented_tub` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya pushes an upside-down cup with an intact base straight into water.
- **C2:** Maya pushes an upside-down cup with a small hole straight into water.
- **T1:** Trapped air blocks incoming water.
- **T2:** Water floods inside right away.
- **Notes:** 12w / 12w; 5w / 5w. Concise household baseline contrasting intact base vs small hole on inverted cup; parent for passive `SM09f`.

### SM09b (`inverted_vessel_blocks_liquid_entry` | `bucket_intact_vs_punctured_pond` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In a pond, Leo presses an intact inverted bucket straight below the surface.
- **C2:** In a pond, Leo presses a punctured inverted bucket straight below the surface.
- **T1:** Enclosed air occupies the bucket.
- **T2:** Pond water fills the bucket.
- **Notes:** 13w / 13w; 5w / 5w. Outdoors baseline contrasting intact vs punctured inverted bucket; parent for `SM09g`.

### SM09c (`inverted_vessel_blocks_liquid_entry` | `jar_unbroken_vs_cracked_oil` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen lowers an unbroken inverted jar filled with nitrogen straight into cooking oil.
- **C2:** Owen lowers a cracked inverted jar filled with nitrogen straight into cooking oil.
- **T1:** Nitrogen resists incoming oil.
- **T2:** Oil surges upward inside.
- **Notes:** 13w / 13w; 4w / 4w. Workshop baseline testing trapped nitrogen against cooking oil in unbroken vs cracked inverted jar.

### SM09d (`inverted_vessel_blocks_liquid_entry` | `jars_sealed_vs_drilled_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Dunked straight upside down in water, the red jar is unbroken and the blue jar is drilled.
- **C2:** Dunked straight upside down in water, the blue jar is unbroken and the red jar is drilled.
- **T1:** Water fills the blue jar.
- **T2:** Water fills the red jar.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting unbroken vs drilled inverted jars; parent for `SM09e`.

### SM09e (`inverted_vessel_blocks_liquid_entry` | `jars_sealed_vs_drilled_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=SM09d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Dunked straight upside down in water, the blue jar is drilled and the red jar is unbroken.
- **C2:** Dunked straight upside down in water, the red jar is drilled and the blue jar is unbroken.
- **T1:** Water fills the blue jar.
- **T2:** Water fills the red jar.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `SM09d`, preserving every word while naming the drilled jar first.

### SM09f (`inverted_vessel_blocks_liquid_entry` | `cup_intact_vs_vented_tub` | `seal_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=SM09a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** An upside-down cup with an intact base is pushed straight into water by Maya.
- **C2:** An upside-down cup with a small hole is pushed straight into water by Maya.
- **T1:** Trapped air blocks incoming water.
- **T2:** Water floods inside right away.
- **Notes:** 14w / 14w; 5w / 5w. Matched passive-voice twin of `SM09a` holding targets fixed.

### SM09g (`inverted_vessel_blocks_liquid_entry` | `bucket_intact_vs_punctured_pond` | `seal_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM09b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In a pond, Leo presses an intact inverted bucket straight below the surface.
- **C2:** In a pond, Leo presses a punctured inverted bucket straight below the surface.
- **T1:** Trapped air claims the space.
- **T2:** Water rushes in to replace air.
- **Notes:** 13w / 13w; 5w / 6w. Matched target-synonym twin of `SM09b` holding contexts fixed.

---

### Sub-scenario 3.2: `trapped_gas_blocks_inflow_and_expansion` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Incoming liquid or an expanding balloon cannot take over space inside a vessel unless the gas already occupying that space has an outlet to escape.*

### SM10a (`trapped_gas_blocks_inflow_and_expansion` | `funnel_sealed_vs_loose_vinegar` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen tapes a funnel tight in a bottle and pours vinegar.
- **C2:** Owen rests a funnel loosely in a bottle and pours vinegar.
- **T1:** Trapped air stalls drainage.
- **T2:** Vinegar drains smoothly downward.
- **Notes:** 11w / 11w; 4w / 4w. Concise funnel-in-bottle baseline with zero `"air"` cue in contexts; parent for `SM10e`.

### SM10b (`trapped_gas_blocks_inflow_and_expansion` | `balloon_intact_vs_punctured_bottle` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora blows breath into a balloon stretched inside an intact bottle.
- **C2:** Nora blows breath into a balloon stretched inside a punctured bottle.
- **T1:** Trapped air resists the balloon.
- **T2:** The balloon swells easily inside.
- **Notes:** 11w / 11w; 5w / 5w. Classic balloon-in-bottle space-filling baseline with zero context negation; parent for `SM10f`.

### SM10c (`trapped_gas_blocks_inflow_and_expansion` | `juice_can_spout_vs_vent` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Tara tilts a full apple juice can with only a narrow spout.
- **C2:** At camp, Tara tilts a full apple juice can with a spout and top vent.
- **T1:** The juice glugs and stalls.
- **T2:** The juice pours steadily out.
- **Notes:** 14w / 15w; 5w / 5w. Tests air-replacement space requirement when draining a full can with vs without a top vent.

### SM10d (`trapped_gas_blocks_inflow_and_expansion` | `bottles_funnel_intact_vs_vented_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** With funnels taped tight for motor oil, the tan bottle is intact and the gray bottle has a pinhole.
- **C2:** With funnels taped tight for motor oil, the gray bottle is intact and the tan bottle has a pinhole.
- **T1:** Oil enters the gray bottle freely.
- **T2:** Oil enters the tan bottle freely.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting intact vs pinhole oil bottles; parent for `SM10g`.

### SM10e (`trapped_gas_blocks_inflow_and_expansion` | `funnel_sealed_vs_loose_vinegar` | `seal_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM10a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen wedges a funnel tightly into a bottle neck and adds vinegar.
- **C2:** Owen sets a funnel loosely into a bottle neck and adds vinegar.
- **T1:** Trapped air stalls drainage.
- **T2:** Vinegar drains smoothly downward.
- **Notes:** 12w / 12w; 4w / 4w. Matched synonym-predicate twin of `SM10a` holding targets fixed.

### SM10f (`trapped_gas_blocks_inflow_and_expansion` | `balloon_intact_vs_punctured_bottle` | `seal_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM10b` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora blows breath into a balloon stretched inside an intact bottle.
- **C2:** Nora blows breath into a balloon stretched inside a punctured bottle.
- **T1:** The balloon does not swell easily.
- **T2:** Trapped air does not block expansion.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `SM10b` with zero negation in contexts.

### SM10g (`trapped_gas_blocks_inflow_and_expansion` | `bottles_funnel_intact_vs_vented_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM10d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** With funnels taped tight for motor oil, the tan bottle is intact and the gray bottle has a pinhole.
- **C2:** With funnels taped tight for motor oil, the gray bottle is intact and the tan bottle has a pinhole.
- **T1:** Oil backs up above the tan bottle.
- **T2:** Oil backs up above the gray bottle.
- **Notes:** 19w / 19w; 7w / 7w. Matched target-polarity converse of `SM10d` querying the intact stalled bottle on identical contexts.

---

### Sub-scenario 3.3: `sealed_vs_vented_gas_volume_support` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Trapped gas maintains an inflated container's volume under load or compression, whereas opening a zipper, valve, or slit lets gas escape so the container collapses flat.*

### SM11a (`sealed_vs_vented_gas_volume_support` | `bag_zipped_vs_unzipped_air` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ben presses a zipped plastic bag filled with air between both palms.
- **C2:** Ben presses an unzipped plastic bag filled with air between both palms.
- **T1:** The bag pushes firmly back.
- **T2:** The bag goes completely limp.
- **Notes:** 12w / 12w; 5w / 5w. Concise household baseline contrasting zipped vs unzipped air-filled bag; parent for `SM11e`.

### SM11b (`sealed_vs_vented_gas_volume_support` | `air_mattress_plugged_vs_open_valve` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tara closes a full air mattress valve and kneels on top.
- **C2:** Tara opens a full air mattress valve and kneels on top.
- **T1:** The mattress supports her knees.
- **T2:** The mattress collapses flat underneath.
- **Notes:** 11w / 11w; 5w / 5w. Closed vs open mattress valve baseline with zero context negation; parent for `SM11f`.

### SM11c (`sealed_vs_vented_gas_volume_support` | `packing_pillow_intact_vs_slit_nitrogen` | `seal_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carton rests on an intact packing pillow filled with nitrogen.
- **C2:** A carton rests on a slit packing pillow filled with nitrogen.
- **T1:** The pillow cushions the carton.
- **T2:** The pillow deflates under load.
- **Notes:** 11w / 11w; 5w / 5w. Shipping baseline contrasting intact vs slit nitrogen packing pillow; parent for past-tense `SM11g`.

### SM11d (`sealed_vs_vented_gas_volume_support` | `pads_plugged_vs_open_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=gas` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Pressed beneath a pack, both pads hold air: the green pad is shut and the gold pad is open.
- **C2:** Pressed beneath a pack, both pads hold air: the gold pad is shut and the green pad is open.
- **T1:** The gold pad loses its air.
- **T2:** The green pad loses its air.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting shut vs open camp air pads; parent for `SM11h`.

### SM11e (`sealed_vs_vented_gas_volume_support` | `bag_zipped_vs_unzipped_air` | `seal_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM11a` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ben squeezes a closed plastic bag full of air between his hands.
- **C2:** Ben squeezes an unsealed plastic bag full of air between his hands.
- **T1:** The bag pushes firmly back.
- **T2:** The bag goes completely limp.
- **Notes:** 12w / 12w; 5w / 5w. Matched synonym-predicate twin of `SM11a` holding targets fixed.

### SM11f (`sealed_vs_vented_gas_volume_support` | `air_mattress_plugged_vs_open_valve` | `seal_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM11b` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tara closes a full air mattress valve and kneels on top.
- **C2:** Tara opens a full air mattress valve and kneels on top.
- **T1:** The mattress does not collapse flat.
- **T2:** The mattress does not support her.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `SM11b` with zero negation in contexts.

### SM11g (`sealed_vs_vented_gas_volume_support` | `packing_pillow_intact_vs_slit_nitrogen` | `seal_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SM11c` | `matter_class=gas` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carton rested on an intact packing pillow filled with nitrogen.
- **C2:** A carton rested on a slit packing pillow filled with nitrogen.
- **T1:** The pillow cushioned the carton.
- **T2:** The pillow deflated under load.
- **Notes:** 11w / 11w; 5w / 5w. Matched past-tense twin of `SM11c`.

### SM11h (`sealed_vs_vented_gas_volume_support` | `pads_plugged_vs_open_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM11d` | `matter_class=gas` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Pressed beneath a pack, both pads hold air: the green pad is shut and the gold pad is open.
- **C2:** Pressed beneath a pack, both pads hold air: the gold pad is shut and the green pad is open.
- **T1:** The green pad stays inflated.
- **T2:** The gold pad stays inflated.
- **Notes:** 19w / 19w; 5w / 5w. Matched target-polarity converse of `SM11d` querying the shut pad on identical contexts.

---

### Sub-scenario 3.4: `reverse_seal_or_vent_from_gas_space` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether liquid floods an inverted cup, whether a balloon inflates inside a bottle, or whether a pressed air cushion collapses flat reveals whether gas is trapped or venting out.*

### SM12a (`reverse_seal_or_vent_from_gas_space` | `inverted_cup_tissue_reverse` | `outcome_swap__seal_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Pushed straight underwater, an inverted cup keeps a taped tissue dry.
- **C2:** Pushed straight underwater, an inverted cup floods and soaks a taped tissue.
- **T1:** The cup base stays intact.
- **T2:** A pinhole vents the base.
- **Notes:** 11w / 12w; 5w / 5w. Concise reverse diagnostic on inverted cup and tissue; parent for `SM12f`.

### SM12b (`reverse_seal_or_vent_from_gas_space` | `air_cushion_collapse_reverse` | `outcome_swap__seal_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Pressed firmly, a bike tire stays firm and pushes back.
- **C2:** Pressed firmly, a bike tire sags right to the rim.
- **T1:** Its valve remains shut tight.
- **T2:** Air leaks through an opening.
- **Notes:** 10w / 10w; 5w / 5w. Concise reverse diagnostic on bike tire valve seal vs leak; parent for past-tense `SM12g`.

### SM12c (`reverse_seal_or_vent_from_gas_space` | `bottle_balloon_inflation_reverse` | `outcome_swap__seal_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stretched inside a bottle, a balloon barely inflates when Sam blows breath into it.
- **C2:** Stretched inside a bottle, a balloon swells large when Sam blows breath into it.
- **T1:** The bottle traps air inside.
- **T2:** A hole lets air escape.
- **Notes:** 14w / 14w; 5w / 5w. Reverse diagnostic inferring intact vs vented bottle from balloon expansion.

### SM12d (`reverse_seal_or_vent_from_gas_space` | `pouches_air_leak_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Pinned under a boot, the brown air pouch goes limp while the gray air pouch resists firmly.
- **C2:** Pinned under a boot, the gray air pouch goes limp while the brown air pouch resists firmly.
- **T1:** The brown pouch leaks air.
- **T2:** The gray pouch leaks air.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) reverse diagnostic; parent for `SM12e`.

### SM12e (`reverse_seal_or_vent_from_gas_space` | `pouches_air_leak_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=SM12d` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Pinned under a boot, the gray air pouch resists firmly while the brown air pouch goes limp.
- **C2:** Pinned under a boot, the brown air pouch resists firmly while the gray air pouch goes limp.
- **T1:** The brown pouch leaks air.
- **T2:** The gray pouch leaks air.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `SM12d`, preserving every word while naming the leaking pouch second.

### SM12f (`reverse_seal_or_vent_from_gas_space` | `inverted_cup_tissue_reverse` | `outcome_swap__seal_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM12a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Pushed straight underwater, an inverted cup keeps a taped tissue dry.
- **C2:** Pushed straight underwater, an inverted cup floods and soaks a taped tissue.
- **T1:** The cup traps air inside.
- **T2:** Air exits through a hole.
- **Notes:** 11w / 12w; 5w / 5w. Matched target-synonym twin of `SM12a` holding contexts fixed.

### SM12g (`reverse_seal_or_vent_from_gas_space` | `air_cushion_collapse_reverse` | `outcome_swap__seal_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SM12b` | `matter_class=gas` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Pressed firmly, a bike tire stayed firm and pushed back.
- **C2:** Pressed firmly, a bike tire sagged right to the rim.
- **T1:** Its valve remained shut tight.
- **T2:** Air leaked through an opening.
- **Notes:** 10w / 10w; 5w / 5w. Matched past-tense twin of `SM12b`.

---

## Skill 4: `granular_vs_liquid_and_solid` (`SM13a–SM16g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands granular solids as a distinct bulk class—dry grains and powders pour and conform along curved dishes unlike a single rigid block, yet pile into sloped mounds and hold slanted top surfaces instead of leveling flat like a liquid.*

### Sub-scenario 4.1: `piling_mound_vs_leveling_flat` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Dumped onto a level surface, dry granular matter piles into a sloped mound or cone, whereas a liquid spreads outward into a flat layer.*

### SM13a (`piling_mound_vs_leveling_flat` | `dry_sand_vs_water_board` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Eli tips a cup of dry sand onto a level board.
- **C2:** Eli tips a cup of water onto a level board.
- **T1:** A peaked mound builds upward.
- **T2:** A flat sheet spreads outward.
- **Notes:** 11w / 10w; 5w / 5w. Concise outdoors baseline contrasting dry sand piling vs water spreading; parent for passive `SM13f`.

### SM13b (`piling_mound_vs_leveling_flat` | `cornmeal_vs_milk_counter` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya empties a scoop of cornmeal onto a level counter.
- **C2:** Maya empties a scoop of milk onto a level counter.
- **T1:** The load heaps into a ridge.
- **T2:** The load runs across the surface.
- **Notes:** 10w / 10w; 6w / 6w. Household baseline contrasting granular cornmeal vs liquid milk; parent for `SM13g`.

### SM13c (`piling_mound_vs_leveling_flat` | `gravel_vs_motor_oil_slab` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A bucket dumps gravel onto a level pavement slab.
- **C2:** A bucket dumps motor oil onto a level pavement slab.
- **T1:** A sloped pile rises up.
- **T2:** A shallow pool widens out.
- **Notes:** 9w / 10w; 5w / 5w. Street-work baseline contrasting coarse gravel vs motor oil on level pavement.

### SM13d (`piling_mound_vs_leveling_flat` | `portions_sugar_vs_apple_juice_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Dumped onto a level tray, the red portion is granulated sugar and the blue portion is apple juice.
- **C2:** Dumped onto a level tray, the blue portion is granulated sugar and the red portion is apple juice.
- **T1:** The red portion mounds upward.
- **T2:** The blue portion mounds upward.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting granulated sugar vs apple juice; parent for `SM13e`.

### SM13e (`piling_mound_vs_leveling_flat` | `portions_sugar_vs_apple_juice_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=SM13d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Dumped onto a level tray, the blue portion is apple juice and the red portion is granulated sugar.
- **C2:** Dumped onto a level tray, the red portion is apple juice and the blue portion is granulated sugar.
- **T1:** The red portion mounds upward.
- **T2:** The blue portion mounds upward.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `SM13d`, preserving every word while naming the granular portion second.

### SM13f (`piling_mound_vs_leveling_flat` | `dry_sand_vs_water_board` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=SM13a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A cup of dry sand is tipped onto a level board by Eli.
- **C2:** A cup of water is tipped onto a level board by Eli.
- **T1:** A peaked mound builds upward.
- **T2:** A flat sheet spreads outward.
- **Notes:** 13w / 12w; 5w / 5w. Matched passive-voice twin of `SM13a` holding targets fixed.

### SM13g (`piling_mound_vs_leveling_flat` | `cornmeal_vs_milk_counter` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM13b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya empties a scoop of cornmeal onto a level counter.
- **C2:** Maya empties a scoop of milk onto a level counter.
- **T1:** The load stacks into a cone.
- **T2:** The load flows into a puddle.
- **Notes:** 10w / 10w; 6w / 6w. Matched target-synonym twin of `SM13b` holding contexts fixed.

---

### Sub-scenario 4.2: `sloped_surface_vs_horizontal_leveling` (7 pairs: 4 core + 3 ctrl)
*Plain goal: After tilting a half-full container and setting it upright, granular matter keeps a sloped top surface, whereas a liquid settles completely horizontal.*

### SM14a (`sloped_surface_vs_horizontal_leveling` | `table_salt_vs_cooking_oil_jar` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Rita shakes a half-full jar of table salt sideways and sets it upright.
- **C2:** Rita shakes a half-full jar of cooking oil sideways and sets it upright.
- **T1:** The top surface stays slanted.
- **T2:** The top surface levels evenly.
- **Notes:** 13w / 13w; 5w / 5w. Household baseline contrasting slanted table salt vs leveled cooking oil; parent for `SM14e`.

### SM14b (`sloped_surface_vs_horizontal_leveling` | `sawdust_vs_motor_oil_bin` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker tilts a half-full bin of sawdust sideways, then sets it upright.
- **C2:** A worker tilts a half-full bin of motor oil sideways, then sets it upright.
- **T1:** The contents rest at a slope.
- **T2:** The contents settle perfectly level.
- **Notes:** 13w / 14w; 6w / 5w. Workshop baseline contrasting sawdust vs motor oil with zero context negation; parent for `SM14f`.

### SM14c (`sloped_surface_vs_horizontal_leveling` | `coffee_grounds_vs_iced_tea_mug` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Leo leans a half-full mug of coffee grounds over and stands it upright.
- **C2:** At camp, Leo leans a half-full mug of iced tea over and stands it upright.
- **T1:** The top keeps a tilted angle.
- **T2:** The top evens straight across.
- **Notes:** 15w / 15w; 6w / 5w. Campsite baseline contrasting granular coffee grounds vs liquid iced tea.

### SM14d (`sloped_surface_vs_horizontal_leveling` | `jars_flour_vs_vinegar_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tilted half-full and set upright, the tan jar holds flour and the gray jar holds vinegar.
- **C2:** Tilted half-full and set upright, the gray jar holds flour and the tan jar holds vinegar.
- **T1:** The gray jar's surface levels out.
- **T2:** The tan jar's surface levels out.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting fine flour vs vinegar; parent for `SM14g`.

### SM14e (`sloped_surface_vs_horizontal_leveling` | `table_salt_vs_cooking_oil_jar` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM14a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Rita tilts a half-full jar of table salt sideways and stands it back up.
- **C2:** Rita tilts a half-full jar of cooking oil sideways and stands it back up.
- **T1:** The top surface stays slanted.
- **T2:** The top surface levels evenly.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `SM14a` holding targets fixed.

### SM14f (`sloped_surface_vs_horizontal_leveling` | `sawdust_vs_motor_oil_bin` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM14b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker tilts a half-full bin of sawdust sideways, then sets it upright.
- **C2:** A worker tilts a half-full bin of motor oil sideways, then sets it upright.
- **T1:** The contents do not level out.
- **T2:** The contents do not hold a slope.
- **Notes:** 13w / 14w; 6w / 7w. Matched negated-target twin of `SM14b` with zero negation in contexts.

### SM14g (`sloped_surface_vs_horizontal_leveling` | `jars_flour_vs_vinegar_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM14d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tilted half-full and set upright, the tan jar holds flour and the gray jar holds vinegar.
- **C2:** Tilted half-full and set upright, the gray jar holds flour and the tan jar holds vinegar.
- **T1:** The tan jar's surface remains tilted.
- **T2:** The gray jar's surface remains tilted.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-polarity converse of `SM14d` querying the flour jar on identical contexts.

---

### Sub-scenario 4.3: `granular_scattering_vs_single_rigid_solid` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Unlike a single rigid solid that lands intact and keeps fixed flat sides, loose granular matter separates into pouring or scattering pieces and conforms along a container's curve.*

### SM15a (`granular_scattering_vs_single_rigid_solid` | `dried_beans_vs_slate_board` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen tips the dried beans out of a tin onto a level board.
- **C2:** Owen tips the slate out of a tin onto a level board.
- **T1:** Loose pieces scatter outward.
- **T2:** One intact piece lands.
- **Notes:** 13w / 12w; 4w / 4w. Matched-determiner (`the`) contrast between coarse dried beans vs single slate; parent for `SM15e`.

### SM15b (`granular_scattering_vs_single_rigid_solid` | `dry_rice_vs_brick_dish` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tara drops the dry rice into a curved dish.
- **C2:** Tara drops the brick into a curved dish.
- **T1:** The contents fill along the curve.
- **T2:** The contents keep rigid straight sides.
- **Notes:** 9w / 8w; 6w / 6w. Concise household contrast between granular dry rice vs rigid brick with zero context negation; parent for `SM15f`.

### SM15c (`granular_scattering_vs_single_rigid_solid` | `dried_lentils_vs_oak_wood_cup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben tilts a cup holding the dried lentils slowly over a bowl.
- **C2:** Ben tilts a cup holding the oak wood slowly over a bowl.
- **T1:** Small grains trickle out steadily.
- **T2:** One solid chunk tumbles out.
- **Notes:** 12w / 12w; 5w / 5w. Contrasts steady granular pouring of dried lentils vs all-at-once tumble of oak wood; parent for `SM15g`.

### SM15d (`granular_scattering_vs_single_rigid_solid` | `bins_wood_chips_vs_steel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Emptied onto level ground, the green bin holds the wood chips and the gold bin holds the steel.
- **C2:** Emptied onto level ground, the gold bin holds the wood chips and the green bin holds the steel.
- **T1:** What leaves the green bin scatters apart.
- **T2:** What leaves the gold bin scatters apart.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`green` ↔ `gold`) contrasting coarse wood chips vs rigid steel; parent for `SM15h`.

### SM15e (`granular_scattering_vs_single_rigid_solid` | `dried_beans_vs_slate_board` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM15a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen dumps the dried beans from a box onto a level bench.
- **C2:** Owen dumps the slate from a box onto a level bench.
- **T1:** Loose pieces scatter outward.
- **T2:** One intact piece lands.
- **Notes:** 12w / 11w; 4w / 4w. Matched synonym-predicate twin of `SM15a` holding targets fixed.

### SM15f (`granular_scattering_vs_single_rigid_solid` | `dry_rice_vs_brick_dish` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM15b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tara drops the dry rice into a curved dish.
- **C2:** Tara drops the brick into a curved dish.
- **T1:** The contents do not stay blocky.
- **T2:** The contents do not conform inside.
- **Notes:** 9w / 8w; 6w / 6w. Matched negated-target twin of `SM15b` with zero negation in contexts.

### SM15g (`granular_scattering_vs_single_rigid_solid` | `dried_lentils_vs_oak_wood_cup` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SM15c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben tilted a cup holding the dried lentils slowly over a bowl.
- **C2:** Ben tilted a cup holding the oak wood slowly over a bowl.
- **T1:** Small grains trickled out steadily.
- **T2:** One solid chunk tumbled out.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense twin of `SM15c`.

### SM15h (`granular_scattering_vs_single_rigid_solid` | `bins_wood_chips_vs_steel_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM15d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Emptied onto level ground, the green bin holds the wood chips and the gold bin holds the steel.
- **C2:** Emptied onto level ground, the gold bin holds the wood chips and the green bin holds the steel.
- **T1:** What leaves the gold bin lands intact.
- **T2:** What leaves the green bin lands intact.
- **Notes:** 18w / 18w; 7w / 7w. Matched target-polarity converse of `SM15d` querying the rigid steel bin on identical contexts.

---

### Sub-scenario 4.4: `reverse_granular_from_heap_or_slope` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether a substance settles at a slant, builds a peaked mound, or separates into a loose heap reveals whether it is granular rather than liquid or a single solid.*

### SM16a (`reverse_granular_from_heap_or_slope` | `tilted_jar_slope_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** After Rita tilts a half-full jar and sets it upright, the top surface stays sloped.
- **C2:** After Rita tilts a half-full jar and sets it upright, the top surface settles horizontal.
- **T1:** The jar holds table salt.
- **T2:** The jar holds cooking oil.
- **Notes:** 15w / 15w; 5w / 5w. Reverse granular vs liquid diagnosis from sloped vs horizontal settling; parent for `SM16f`.

### SM16b (`reverse_granular_from_heap_or_slope` | `scoop_mound_vs_puddle_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** As Sam tips a scoop onto a level bench, the load builds a peaked mound.
- **C2:** As Sam tips a scoop onto a level bench, the load spreads into a puddle.
- **T1:** The scoop carries sawdust.
- **T2:** The scoop carries vinegar.
- **Notes:** 15w / 15w; 4w / 4w. Reverse granular vs liquid diagnosis from mound vs puddle; parent for past-tense `SM16g`.

### SM16c (`reverse_granular_from_heap_or_slope` | `bucket_scatter_vs_intact_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Dumped from a bucket onto level dirt, the load separates into a loose heap.
- **C2:** Dumped from a bucket onto level dirt, the load lands intact as one block.
- **T1:** The bucket contained plastic beads.
- **T2:** The bucket contained hard plastic.
- **Notes:** 14w / 14w; 5w / 5w. Same-material different-form reverse diagnostic (`plastic beads` vs `hard plastic`).

### SM16d (`reverse_granular_from_heap_or_slope` | `bowls_mound_vs_level_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Shaken sideways and set upright, the brown bowl stays sloped while the gray bowl settles level.
- **C2:** Shaken sideways and set upright, the gray bowl stays sloped while the brown bowl settles level.
- **T1:** The brown bowl encloses dry grains.
- **T2:** The gray bowl encloses dry grains.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `SM16e`.

### SM16e (`reverse_granular_from_heap_or_slope` | `bowls_mound_vs_level_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=SM16d` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Shaken sideways and set upright, the gray bowl settles level while the brown bowl stays sloped.
- **C2:** Shaken sideways and set upright, the brown bowl settles level while the gray bowl stays sloped.
- **T1:** The brown bowl encloses dry grains.
- **T2:** The gray bowl encloses dry grains.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `SM16d`, preserving every word while naming the granular bowl second.

### SM16f (`reverse_granular_from_heap_or_slope` | `tilted_jar_slope_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM16a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** After Rita tilts a half-full jar and sets it upright, the top surface stays sloped.
- **C2:** After Rita tilts a half-full jar and sets it upright, the top surface settles horizontal.
- **T1:** Table salt fills the jar.
- **T2:** Cooking oil fills the jar.
- **Notes:** 15w / 15w; 5w / 5w. Matched target-synonym twin of `SM16a` holding contexts fixed.

### SM16g (`reverse_granular_from_heap_or_slope` | `scoop_mound_vs_puddle_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=SM16b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** As Sam tipped a scoop onto a level bench, the load built a peaked mound.
- **C2:** As Sam tipped a scoop onto a level bench, the load spread into a puddle.
- **T1:** The scoop carried sawdust.
- **T2:** The scoop carried vinegar.
- **Notes:** 15w / 15w; 4w / 4w. Matched past-tense twin of `SM16b`.

---

## Skill 5: `states_of_matter_dissociation` (`SM17a–SM20h`, 4 sub-scenarios, 31 pairs)

*Plain definition: Tests whether the model follows genuine state-of-matter physics rather than misleading surface cues—recognizing that thick liquids still level flat while fine powders stay heaped, porous sponges shrink by expelling trapped air while soft non-porous solids preserve volume, empty-looking vessels still hold invisible air, and dense visible clouds disperse while clear solids and liquids stay put.*

### Sub-scenario 5.1: `viscosity_and_fineness_vs_liquid_leveling` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Separates `"thick"` vs. `"fine"` lexical cues from matter state—thick liquids settle flat over time while light fine powders stay heaped or slanted.*

### SM17a (`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=SM17b` | `grid=SM17` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Settling on a level tray, the red portion is runny water and the blue portion is coarse gravel.
- **C2:** Settling on a level tray, the blue portion is runny water and the red portion is coarse gravel.
- **T1:** The red portion levels flat.
- **T2:** The blue portion levels flat.
- **Notes:** 18w / 18w; 5w / 5w. Grid `SM17` aligned cell (`runny` aligns with leveling, `coarse` with mounding), correct entity first; parent for `SM17e`.

### SM17b (`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=SM17a` | `grid=SM17` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Settling on a level tray, the red portion is thick honey and the blue portion is fine flour.
- **C2:** Settling on a level tray, the blue portion is thick honey and the red portion is fine flour.
- **T1:** The red portion levels flat.
- **T2:** The blue portion levels flat.
- **Notes:** 18w / 18w; 5w / 5w. Grid `SM17` conflicting cell (`thick` conflicts with leveling, `fine` with mounding), correct entity first; parent for `SM17f`.

### SM17c (`viscosity_and_fineness_vs_liquid_leveling` | `cornstarch_vs_molasses_plate` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Zoe tips fine cornstarch onto a level plate and waits awhile.
- **C2:** Zoe tips thick molasses onto a level plate and waits awhile.
- **T1:** A mound remains heaped upright.
- **T2:** A smooth puddle spreads outward.
- **Notes:** 11w / 11w; 5w / 5w. Single-entity conflicting dissociation contrasting fine cornstarch vs thick molasses; parent for passive `SM17g`.

### SM17d (`viscosity_and_fineness_vs_liquid_leveling` | `cocoa_powder_vs_corn_syrup_jar` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Tilted sideways and set upright, a half-full jar of fine cocoa powder rests briefly.
- **C2:** Tilted sideways and set upright, a half-full jar of thick corn syrup rests briefly.
- **T1:** Its surface keeps a slant.
- **T2:** Its surface settles level across.
- **Notes:** 14w / 14w; 5w / 5w. Single-entity conflicting dissociation contrasting fine cocoa powder vs thick corn syrup; parent for `SM17h`.

### SM17e (`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=SM17a` | `grid=SM17` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Settling on a level tray, the blue portion is coarse gravel and the red portion is runny water.
- **C2:** Settling on a level tray, the red portion is coarse gravel and the blue portion is runny water.
- **T1:** The red portion levels flat.
- **T2:** The blue portion levels flat.
- **Notes:** 18w / 18w; 5w / 5w. Grid `SM17` aligned mention-order twin of `SM17a`, preserving every word while naming the leveling liquid second.

### SM17f (`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=SM17b` | `grid=SM17` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Settling on a level tray, the blue portion is fine flour and the red portion is thick honey.
- **C2:** Settling on a level tray, the red portion is fine flour and the blue portion is thick honey.
- **T1:** The red portion levels flat.
- **T2:** The blue portion levels flat.
- **Notes:** 18w / 18w; 5w / 5w. Grid `SM17` conflicting mention-order twin of `SM17b`, preserving every word while naming thick honey second.

### SM17g (`viscosity_and_fineness_vs_liquid_leveling` | `cornstarch_vs_molasses_plate` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=SM17c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Fine cornstarch is tipped onto a level plate and left awhile by Zoe.
- **C2:** Thick molasses is tipped onto a level plate and left awhile by Zoe.
- **T1:** A mound remains heaped upright.
- **T2:** A smooth puddle spreads outward.
- **Notes:** 13w / 13w; 5w / 5w. Matched passive-voice twin of `SM17c` holding targets fixed.

### SM17h (`viscosity_and_fineness_vs_liquid_leveling` | `cocoa_powder_vs_corn_syrup_jar` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=SM17d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Shaken sideways and stood upright, a half-full jar of light cocoa powder sits briefly.
- **C2:** Shaken sideways and stood upright, a half-full jar of heavy corn syrup sits briefly.
- **T1:** Its surface keeps a slant.
- **T2:** Its surface settles level across.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `SM17d` holding targets fixed.

---

### Sub-scenario 5.2: `porous_air_compression_vs_solid_bulk` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Separates expelling trapped air from porous solids (`foam sponge`, `cotton ball`, `felt`) from true bulk compression, and separates shape yielding in soft non-porous solids (`modeling clay`, `rubber`, `silicone`, `soft wax`) from volume compression in gases.*

### SM18a (`porous_air_compression_vs_solid_bulk` | `foam_sponge_vs_rubber_tub` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Kira presses a dry foam sponge underwater inside a tub.
- **C2:** Kira presses a solid rubber block underwater inside a tub.
- **T1:** Air bubbles escape as volume drops.
- **T2:** Total volume stays unchanged throughout.
- **Notes:** 10w / 10w; 6w / 5w. Contrasts air-pocket expulsion in porous foam sponge vs incompressible rubber; parent for `SM18e`.

### SM18b (`porous_air_compression_vs_solid_bulk` | `modeling_clay_vs_air_pouch_boards` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen squashes a lump of modeling clay tightly between two boards.
- **C2:** Owen squashes a knotted pouch of air tightly between two boards.
- **T1:** Shape changes while volume stays fixed.
- **T2:** Gas packs into a smaller volume.
- **Notes:** 11w / 11w; 6w / 6w. Separates shape yielding in soft solid modeling clay from gas volume compression with zero context negation; parent for `SM18f`.

### SM18c (`porous_air_compression_vs_solid_bulk` | `cotton_ball_vs_silicone_pan` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Under water in a camp pan, Leo pinches a dry cotton ball tightly.
- **C2:** Under water in a camp pan, Leo pinches a silicone block tightly.
- **T1:** Bubbles rise as volume shrinks.
- **T2:** The piece keeps full volume.
- **Notes:** 13w / 12w; 5w / 5w. Contrasts air-pocket expulsion in porous cotton ball vs non-porous silicone; parent for past-tense `SM18h`.

### SM18d (`porous_air_compression_vs_solid_bulk` | `pads_felt_vs_soft_wax_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Pressed underwater, the brown pad is dry felt and the gray pad is soft wax.
- **C2:** Pressed underwater, the gray pad is dry felt and the brown pad is soft wax.
- **T1:** The brown pad releases air bubbles.
- **T2:** The gray pad releases air bubbles.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) contrasting porous felt vs non-porous soft wax; parent for `SM18g`.

### SM18e (`porous_air_compression_vs_solid_bulk` | `foam_sponge_vs_rubber_tub` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=SM18a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Kira presses a dry foam sponge underwater inside a tub.
- **C2:** Kira presses a solid rubber block underwater inside a tub.
- **T1:** Trapped air exits as it shrinks.
- **T2:** Its bulk volume remains constant.
- **Notes:** 10w / 10w; 6w / 5w. Matched target-synonym twin of `SM18a` holding contexts fixed.

### SM18f (`porous_air_compression_vs_solid_bulk` | `modeling_clay_vs_air_pouch_boards` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM18b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen squashes a lump of modeling clay tightly between two boards.
- **C2:** Owen squashes a knotted pouch of air tightly between two boards.
- **T1:** Total volume does not shrink smaller.
- **T2:** Total volume does not stay fixed.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `SM18b` with zero negation in contexts.

### SM18g (`porous_air_compression_vs_solid_bulk` | `pads_felt_vs_soft_wax_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=SM18d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Pressed underwater, the brown pad is dry felt and the gray pad is soft wax.
- **C2:** Pressed underwater, the gray pad is dry felt and the brown pad is soft wax.
- **T1:** The gray pad preserves its volume.
- **T2:** The brown pad preserves its volume.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-polarity converse of `SM18d` querying the non-porous soft wax pad on identical contexts.

### SM18h (`porous_air_compression_vs_solid_bulk` | `cotton_ball_vs_silicone_pan` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SM18c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Under water in a camp pan, Leo pinched a dry cotton ball tightly.
- **C2:** Under water in a camp pan, Leo pinched a silicone block tightly.
- **T1:** Bubbles rose as volume shrank.
- **T2:** The piece kept full volume.
- **Notes:** 13w / 12w; 5w / 5w. Matched past-tense twin of `SM18c`.

---

### Sub-scenario 5.3: `invisible_gas_vs_empty_space` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Overcomes the `"empty-looking = nothing inside"` cue—an empty-looking closed or intact vessel still holds invisible air that pushes back or blocks incoming liquid.*

### SM19a (`invisible_gas_vs_empty_space` | `empty_bottle_lid_on_vs_off` | `seal_swap__concept_swap` | `forward` | `tier=dissociation` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya screws the lid onto an empty-looking bottle and presses its sides.
- **C2:** Maya leaves the lid off an empty-looking bottle and presses its sides.
- **T1:** Invisible air pushes back inside.
- **T2:** The sides press inward together.
- **Notes:** 12w / 12w; 5w / 5w. Tests that an empty-looking lidded bottle still traps invisible air; parent for `SM19e`.

### SM19b (`invisible_gas_vs_empty_space` | `empty_looking_funnel_intact_vs_vented` | `seal_swap__concept_swap` | `forward` | `tier=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Looking empty, an intact bottle has a funnel taped tight in its neck for water.
- **C2:** Looking empty, a punctured bottle has a funnel taped tight in its neck for water.
- **T1:** Invisible air stalls incoming water.
- **T2:** Water drains freely inside.
- **Notes:** 15w / 15w; 5w / 4w. Dissociates `"looking empty"` from empty space with zero context negation; parent for `SM19f`.

### SM19c (`invisible_gas_vs_empty_space` | `empty_syringe_thumb_vs_open` | `seal_swap__concept_swap` | `forward` | `tier=dissociation` | `matter_class=gas` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Holding a thumb over an empty-looking syringe tip, Sam pushes the plunger down.
- **C2:** Leaving an empty-looking syringe tip open, Sam pushes the plunger down.
- **T1:** Trapped air stops the plunger midway.
- **T2:** The plunger bottoms out completely.
- **Notes:** 13w / 11w; 6w / 5w. Tests invisible air resistance in an empty-looking syringe; parent for past-tense `SM19g`.

### SM19d (`invisible_gas_vs_empty_space` | `cups_empty_looking_submerged_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Looking empty upside down in a pond, the tan cup is unbroken and the gray cup is drilled.
- **C2:** Looking empty upside down in a pond, the gray cup is unbroken and the tan cup is drilled.
- **T1:** Invisible air blocks the tan cup.
- **T2:** Invisible air blocks the gray cup.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) dissociating empty appearance from trapped air.

### SM19e (`invisible_gas_vs_empty_space` | `empty_bottle_lid_on_vs_off` | `seal_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=SM19a` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya twists the lid shut on an empty-looking bottle and grips its sides.
- **C2:** Maya keeps the lid off an empty-looking bottle and grips its sides.
- **T1:** Invisible air pushes back inside.
- **T2:** The sides press inward together.
- **Notes:** 13w / 12w; 5w / 5w. Matched synonym-predicate twin of `SM19a` holding targets fixed.

### SM19f (`invisible_gas_vs_empty_space` | `empty_looking_funnel_intact_vs_vented` | `seal_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=SM19b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Looking empty, an intact bottle has a funnel taped tight in its neck for water.
- **C2:** Looking empty, a punctured bottle has a funnel taped tight in its neck for water.
- **T1:** Water does not drain freely inside.
- **T2:** Invisible air does not stall drainage.
- **Notes:** 15w / 15w; 6w / 6w. Matched negated-target twin of `SM19b` with zero negation in contexts.

### SM19g (`invisible_gas_vs_empty_space` | `empty_syringe_thumb_vs_open` | `seal_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=SM19c` | `matter_class=gas` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Holding a thumb over an empty-looking syringe tip, Sam pushed the plunger down.
- **C2:** Leaving an empty-looking syringe tip open, Sam pushed the plunger down.
- **T1:** Trapped air stopped the plunger midway.
- **T2:** The plunger bottomed out completely.
- **Notes:** 13w / 11w; 6w / 5w. Matched past-tense twin of `SM19c`.

---

### Sub-scenario 5.4: `visibility_cue_vs_state_behavior` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Decouples visual opacity from matter state—dense visible clouds (`smoke`, `fog`) still disperse freely instead of holding shape, while clear liquids and solids (`water`, `rubbing alcohol`, `glass`) stay pooled or keep fixed edges.*

### SM20a (`visibility_cue_vs_state_behavior` | `room_disperse_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=SM20b` | `grid=SM20` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Uncorked in a room, the red jar holds invisible helium and the blue jar holds thick honey.
- **C2:** Uncorked in a room, the blue jar holds invisible helium and the red jar holds thick honey.
- **T1:** The red substance disperses throughout.
- **T2:** The blue substance disperses throughout.
- **Notes:** 17w / 17w; 5w / 5w. Grid `SM20` aligned cell (`invisible` aligns with dispersing, `thick` with staying), correct entity first; parent for `SM20e`.

### SM20b (`visibility_cue_vs_state_behavior` | `room_disperse_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=SM20a` | `grid=SM20` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Uncorked in a room, the red jar holds dense smoke and the blue jar holds clear water.
- **C2:** Uncorked in a room, the blue jar holds dense smoke and the red jar holds clear water.
- **T1:** The red substance disperses throughout.
- **T2:** The blue substance disperses throughout.
- **Notes:** 17w / 17w; 5w / 5w. Grid `SM20` conflicting cell (`dense` conflicts with dispersing, `clear` with staying), correct entity first; parent for `SM20f`.

### SM20c (`visibility_cue_vs_state_behavior` | `smoke_vs_glass_box` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Lifting a lid off a box leaves dense smoke in a still hall.
- **C2:** Lifting a lid off a box leaves clear glass in a still hall.
- **T1:** The contents drift apart freely.
- **T2:** The contents hold fixed edges.
- **Notes:** 13w / 13w; 5w / 5w. Single-entity conflicting dissociation contrasting opaque dispersing smoke vs transparent rigid glass; parent for `SM20g`.

### SM20d (`visibility_cue_vs_state_behavior` | `jars_fog_vs_rubbing_alcohol_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Left open indoors, the green jar holds thick fog and the gold jar holds clear rubbing alcohol.
- **C2:** Left open indoors, the gold jar holds thick fog and the green jar holds clear rubbing alcohol.
- **T1:** The green jar empties quickly.
- **T2:** The gold jar empties quickly.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`green` ↔ `gold`) contrasting dense fog vs clear rubbing alcohol; parent for `SM20h`.

### SM20e (`visibility_cue_vs_state_behavior` | `room_disperse_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=SM20a` | `grid=SM20` | `row_factor=aligned` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Uncorked in a room, the blue jar holds thick honey and the red jar holds invisible helium.
- **C2:** Uncorked in a room, the red jar holds thick honey and the blue jar holds invisible helium.
- **T1:** The red substance disperses throughout.
- **T2:** The blue substance disperses throughout.
- **Notes:** 17w / 17w; 5w / 5w. Grid `SM20` aligned mention-order twin of `SM20a`, preserving every word while naming helium second.

### SM20f (`visibility_cue_vs_state_behavior` | `room_disperse_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=SM20b` | `grid=SM20` | `row_factor=conflicting` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Uncorked in a room, the blue jar holds clear water and the red jar holds dense smoke.
- **C2:** Uncorked in a room, the red jar holds clear water and the blue jar holds dense smoke.
- **T1:** The red substance disperses throughout.
- **T2:** The blue substance disperses throughout.
- **Notes:** 17w / 17w; 5w / 5w. Grid `SM20` conflicting mention-order twin of `SM20b`, preserving every word while naming dense smoke second.

### SM20g (`visibility_cue_vs_state_behavior` | `smoke_vs_glass_box` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=SM20c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Lifting a lid off a box leaves dense smoke in a still hall.
- **C2:** Lifting a lid off a box leaves clear glass in a still hall.
- **T1:** The contents scatter into thin air.
- **T2:** The contents keep their rigid form.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym twin of `SM20c` holding contexts fixed.

### SM20h (`visibility_cue_vs_state_behavior` | `jars_fog_vs_rubbing_alcohol_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=SM20d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Left open indoors, the green jar holds thick fog and the gold jar holds clear rubbing alcohol.
- **C2:** Left open indoors, the gold jar holds thick fog and the green jar holds clear rubbing alcohol.
- **T1:** The gold jar retains its contents.
- **T2:** The green jar retains its contents.
- **Notes:** 17w / 17w; 6w / 6w. Matched target-polarity converse of `SM20d` querying the rubbing alcohol jar on identical contexts.
