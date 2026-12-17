# Material properties: states_of_matter_and_compressibility

Compiled release `material_properties_v0_1` containing **147 pairs** across **1 family**, **5 skills**, **20 sub-scenarios**, and **80 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `states_of_matter_and_compressibility` | `shape_and_volume_retention` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `states_of_matter_and_compressibility` | `compressibility_and_bulk_yield` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `states_of_matter_and_compressibility` | `trapped_gas_and_space_filling` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `states_of_matter_and_compressibility` | `granular_vs_liquid_and_solid` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `states_of_matter_and_compressibility` | `states_of_matter_dissociation` | 4 | 16 | 31 (16 + 15) | 20.00% |

## Family: `states_of_matter_and_compressibility` (80 scenes, 147 pairs)

### SM01a (skill=`shape_and_volume_retention` | sub=`solid_vs_liquid_shape_retention` | `granite_vs_milk_bowl` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya moves a sample of granite from a tall mug into a wide bowl.

**Context2:** Maya moves a sample of milk from a tall mug into a wide bowl.

**Target1:** The sample keeps its fixed shape.

**Target2:** The sample conforms to the walls.

Review: 14w / 14w; 6w / 6w. Neutral transfer baseline contrasting solid granite vs liquid milk; parent for passive `SM01f`.

### SM01b (skill=`shape_and_volume_retention` | sub=`solid_vs_liquid_shape_retention` | `brass_vs_water_tray` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen empties some brass from a tin onto a level tray.

**Context2:** Owen empties some water from a tin onto a level tray.

**Target1:** The material keeps its original outline.

**Target2:** The material spreads into a thin layer.

Review: 11w / 11w; 6w / 7w. Workshop baseline contrasting solid brass vs liquid water on a level surface; parent for `SM01g`.

### SM01c (skill=`shape_and_volume_retention` | sub=`solid_vs_liquid_shape_retention` | `oak_wood_vs_apple_juice_pan` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Tara transfers a portion of oak wood from a cup into a pan.

**Context2:** At camp, Tara transfers a portion of apple juice from a cup into a pan.

**Target1:** The portion holds its own edges.

**Target2:** The portion takes the vessel's shape.

Review: 15w / 15w; 6w / 6w. Campsite baseline contrasting solid oak wood vs liquid apple juice with neutral portion wording.

### SM01d (skill=`shape_and_volume_retention` | sub=`solid_vs_liquid_shape_retention` | `copper_vs_cooking_oil_cart_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tipped onto a level cart, the red batch is copper and the blue batch is cooking oil.

**Context2:** Tipped onto a level cart, the blue batch is copper and the red batch is cooking oil.

**Target1:** The blue batch spreads outward.

**Target2:** The red batch spreads outward.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) querying the second-mentioned liquid batch; parent for `SM01e`.

### SM01e (skill=`shape_and_volume_retention` | sub=`solid_vs_liquid_shape_retention` | `copper_vs_cooking_oil_cart_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM01d` | parent=`SM01d`)

**Context1:** Tipped onto a level cart, the blue batch is cooking oil and the red batch is copper.

**Context2:** Tipped onto a level cart, the red batch is cooking oil and the blue batch is copper.

**Target1:** The blue batch spreads outward.

**Target2:** The red batch spreads outward.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `SM01d`, preserving every word while naming the spreading liquid first.

### SM01f (skill=`shape_and_volume_retention` | sub=`solid_vs_liquid_shape_retention` | `granite_vs_milk_bowl` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM01a` | parent=`SM01a`)

**Context1:** A sample of granite is moved from a tall mug into a wide bowl by Maya.

**Context2:** A sample of milk is moved from a tall mug into a wide bowl by Maya.

**Target1:** The sample keeps its fixed shape.

**Target2:** The sample conforms to the walls.

Review: 16w / 16w; 6w / 6w. Matched passive-voice twin of `SM01a` holding targets fixed.

### SM01g (skill=`shape_and_volume_retention` | sub=`solid_vs_liquid_shape_retention` | `brass_vs_water_tray` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM01b` | parent=`SM01b`)

**Context1:** Owen empties some brass from a tin onto a level tray.

**Context2:** Owen empties some water from a tin onto a level tray.

**Target1:** The shape remains unchanged.

**Target2:** A puddle spreads outward.

Review: 11w / 11w; 4w / 4w. Matched target-synonym twin of `SM01b` holding contexts fixed.

### SM02a (skill=`shape_and_volume_retention` | sub=`liquid_vs_gas_vessel_filling` | `vinegar_vs_perfume_vapor_jar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sam puts a tiny amount of vinegar inside a closed jar.

**Context2:** Sam puts a tiny amount of perfume vapor inside a closed jar.

**Target1:** It stays in one shallow layer.

**Target2:** It spreads through the whole space.

Review: 11w / 12w; 6w / 6w. Household baseline contrasting liquid vinegar vs gas perfume vapor inside a closed jar; parent for `SM02e`.

### SM02b (skill=`shape_and_volume_retention` | sub=`liquid_vs_gas_vessel_filling` | `motor_oil_vs_nitrogen_tank` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker feeds a small measure of motor oil into an empty lidded tank.

**Context2:** A worker feeds a small measure of nitrogen into an empty lidded tank.

**Target1:** Only the base holds the measure.

**Target2:** The whole interior holds the measure.

Review: 14w / 13w; 6w / 6w. Workshop tank baseline contrasting liquid motor oil vs nitrogen gas with zero context negation; parent for `SM02f`.

### SM02c (skill=`shape_and_volume_retention` | sub=`liquid_vs_gas_vessel_filling` | `apple_juice_vs_helium_bottle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:7/7 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Inside a corked bottle, Eli adds a tiny bit of apple juice.

**Context2:** Inside a corked bottle, Eli adds a tiny bit of helium.

**Target1:** The substance collects in the lowest part.

**Target2:** The substance expands through the entire space.

Review: 12w / 11w; 7w / 7w. Tests helium vessel-filling vs liquid pooling without buoyancy or floating cues.

### SM02d (skill=`shape_and_volume_retention` | sub=`liquid_vs_gas_vessel_filling` | `jars_honey_vs_oxygen_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Each lidded canister holds a tiny amount: the tan canister holds honey and the gray canister holds oxygen.

**Context2:** Each lidded canister holds a tiny amount: the gray canister holds honey and the tan canister holds oxygen.

**Target1:** The gray canister fills completely inside.

**Target2:** The tan canister fills completely inside.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) querying the gas-filled canister; parent for `SM02g`.

### SM02e (skill=`shape_and_volume_retention` | sub=`liquid_vs_gas_vessel_filling` | `vinegar_vs_perfume_vapor_jar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM02a` | parent=`SM02a`)

**Context1:** Sam seals a small quantity of vinegar inside an empty jar.

**Context2:** Sam seals a small quantity of perfume vapor inside an empty jar.

**Target1:** It stays in one shallow layer.

**Target2:** It spreads through the whole space.

Review: 11w / 12w; 6w / 6w. Matched synonym-predicate twin of `SM02a` holding targets fixed.

### SM02f (skill=`shape_and_volume_retention` | sub=`liquid_vs_gas_vessel_filling` | `motor_oil_vs_nitrogen_tank` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM02b` | parent=`SM02b`)

**Context1:** A worker feeds a small measure of motor oil into an empty lidded tank.

**Context2:** A worker feeds a small measure of nitrogen into an empty lidded tank.

**Target1:** The upper chamber does not hold any.

**Target2:** The measure does not stay down low.

Review: 14w / 13w; 7w / 7w. Matched negated-target twin of `SM02b` with zero negation in contexts.

### SM02g (skill=`shape_and_volume_retention` | sub=`liquid_vs_gas_vessel_filling` | `jars_honey_vs_oxygen_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM02d` | parent=`SM02d`)

**Context1:** Each lidded canister holds a tiny amount: the tan canister holds honey and the gray canister holds oxygen.

**Context2:** Each lidded canister holds a tiny amount: the gray canister holds honey and the tan canister holds oxygen.

**Target1:** The tan canister keeps its contents down low.

**Target2:** The gray canister keeps its contents down low.

Review: 18w / 18w; 8w / 8w. Matched target-polarity converse of `SM02d` querying the liquid-holding canister on identical contexts.

### SM03a (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `cooking_oil_vs_mint_scent_bottle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo opens a thermos holding cooking oil on a table and steps back.

**Context2:** Leo opens a thermos holding mint scent on a table and steps back.

**Target1:** The contents stay settled inside.

**Target2:** The contents drift out freely.

Review: 13w / 13w; 5w / 5w. Household baseline contrasting open-thermos liquid retention vs gas dispersal; parent for `SM03e`.

### SM03b (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `orange_juice_vs_natural_gas_flask` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a shed, Nora uncaps a flask holding orange juice and leaves it upright.

**Context2:** In a shed, Nora uncaps a flask holding natural gas and leaves it upright.

**Target1:** The flask keeps its contents at the base.

**Target2:** The flask loses its contents into open air.

Review: 14w / 14w; 8w / 8w. Shed baseline contrasting liquid orange juice vs natural gas with zero context negation; parent for `SM03f`.

### SM03c (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `chalk_vs_cooking_aroma_tin` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:7/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** By a calm trail, Ben removes the lid from a lunchbox holding chalk.

**Context2:** By a calm trail, Ben removes the lid from a lunchbox holding cooking aroma.

**Target1:** It rests undisturbed in the lowest part.

**Target2:** It disperses into the surrounding air.

Review: 13w / 14w; 7w / 6w. Outdoors baseline contrasting solid chalk vs gaseous cooking aroma in an opened lunchbox; parent for past-tense `SM03g`.

### SM03d (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `tubes_tomato_juice_vs_helium_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Left standing open on a bench, the green tube holds tomato juice and the gold tube holds helium.

**Context2:** Left standing open on a bench, the gold tube holds tomato juice and the green tube holds helium.

**Target1:** The gold tube empties into open air.

**Target2:** The green tube empties into open air.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`green` ↔ `gold`) contrasting open-top liquid retention vs helium escape; parent for `SM03h`.

### SM03e (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `cooking_oil_vs_mint_scent_bottle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM03a` | parent=`SM03a`)

**Context1:** Leo unseals a canteen containing cooking oil on a counter and walks away.

**Context2:** Leo unseals a canteen containing mint scent on a counter and walks away.

**Target1:** The contents stay settled inside.

**Target2:** The contents drift out freely.

Review: 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `SM03a` holding targets fixed.

### SM03f (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `orange_juice_vs_natural_gas_flask` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:8/8 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM03b` | parent=`SM03b`)

**Context1:** In a shed, Nora uncaps a flask holding orange juice and leaves it upright.

**Context2:** In a shed, Nora uncaps a flask holding natural gas and leaves it upright.

**Target1:** The contents do not escape into the shed.

**Target2:** The contents do not stay at the base.

Review: 14w / 14w; 8w / 8w. Matched negated-target twin of `SM03b` with zero negation in contexts.

### SM03g (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `chalk_vs_cooking_aroma_tin` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:7/6 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM03c` | parent=`SM03c`)

**Context1:** By a calm trail, Ben removed the lid from a lunchbox holding chalk.

**Context2:** By a calm trail, Ben removed the lid from a lunchbox holding cooking aroma.

**Target1:** It rested undisturbed in the lowest part.

**Target2:** It dispersed into the surrounding air.

Review: 13w / 14w; 7w / 6w. Matched past-tense twin of `SM03c`.

### SM03h (skill=`shape_and_volume_retention` | sub=`open_container_retention_vs_gas_escape` | `tubes_tomato_juice_vs_helium_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM03d` | parent=`SM03d`)

**Context1:** Left standing open on a bench, the green tube holds tomato juice and the gold tube holds helium.

**Context2:** Left standing open on a bench, the gold tube holds tomato juice and the green tube holds helium.

**Target1:** The green tube keeps its contents down low.

**Target2:** The gold tube keeps its contents down low.

Review: 18w / 18w; 8w / 8w. Matched target-polarity converse of `SM03d` querying the liquid-retaining tube on identical contexts.

### SM04a (skill=`shape_and_volume_retention` | sub=`reverse_state_from_shape_or_spreading` | `uncorked_flask_fluid_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/16, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Nora uncorks a flask in a still room, and the tinted fluid stays pooled at the base.

**Context2:** Nora uncorks a flask in a still room, and the tinted fluid disperses throughout the room.

**Target1:** The flask held a liquid.

**Target2:** The flask held a gas.

Review: 17w / 16w; 5w / 5w. Anonymous-substance reverse diagnostic using `"tinted fluid"` to rule out solids; parent for `SM04f`.

### SM04b (skill=`shape_and_volume_retention` | sub=`reverse_state_from_shape_or_spreading` | `tin_to_dish_shape_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Moved from a square tin into a round dish, the contents keep their straight edges.

**Context2:** Moved from a square tin into a round dish, the contents spread to fit the curve.

**Target1:** The contents are oak wood.

**Target2:** The contents are maple syrup.

Review: 15w / 16w; 5w / 5w. Reverse substance identification omitting `"solid"`/`"liquid"` from targets; parent for past-tense `SM04g`.

### SM04c (skill=`shape_and_volume_retention` | sub=`reverse_state_from_shape_or_spreading` | `closed_crate_fluid_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Released inside a closed crate, a small amount of fluid stays gathered in the lowest part.

**Context2:** Released inside a closed crate, a small amount of fluid spreads to fill every upper corner.

**Target1:** The substance is a liquid.

**Target2:** The substance is a gas.

Review: 16w / 16w; 5w / 5w. Anonymous-substance reverse diagnostic contrasting closed-crate bottom pooling vs whole-volume expansion.

### SM04d (skill=`shape_and_volume_retention` | sub=`reverse_state_from_shape_or_spreading` | `bowls_shape_vs_flow_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Set in wide bowls, the brown material keeps its corners while the gray material pools down low.

**Context2:** Set in wide bowls, the gray material keeps its corners while the brown material pools down low.

**Target1:** The brown material is a solid.

**Target2:** The gray material is a solid.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `SM04e`.

### SM04e (skill=`shape_and_volume_retention` | sub=`reverse_state_from_shape_or_spreading` | `bowls_shape_vs_flow_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`SM04d` | parent=`SM04d`)

**Context1:** Set in wide bowls, the gray material pools down low while the brown material keeps its corners.

**Context2:** Set in wide bowls, the brown material pools down low while the gray material keeps its corners.

**Target1:** The brown material is a solid.

**Target2:** The gray material is a solid.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `SM04d`, preserving every word while naming the solid material second.

### SM04f (skill=`shape_and_volume_retention` | sub=`reverse_state_from_shape_or_spreading` | `uncorked_flask_fluid_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/16, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`SM04a` | parent=`SM04a`)

**Context1:** Nora uncorks a flask in a still room, and the tinted fluid stays pooled at the base.

**Context2:** Nora uncorks a flask in a still room, and the tinted fluid disperses throughout the room.

**Target1:** The substance inside was liquid.

**Target2:** The substance inside was gas.

Review: 17w / 16w; 5w / 5w. Matched target-synonym twin of `SM04a` holding contexts fixed.

### SM04g (skill=`shape_and_volume_retention` | sub=`reverse_state_from_shape_or_spreading` | `tin_to_dish_shape_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/16, T:5/5 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM04b` | parent=`SM04b`)

**Context1:** Moved from a square tin into a round dish, the contents kept their straight edges.

**Context2:** Moved from a square tin into a round dish, the contents spread to fit the curve.

**Target1:** The contents were oak wood.

**Target2:** The contents were maple syrup.

Review: 15w / 16w; 5w / 5w. Matched past-tense twin of `SM04b`.

### SM05a (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_liquid_compression` | `carbon_dioxide_vs_water_syringe` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** With the tip plugged, Owen presses the plunger of a syringe filled with carbon dioxide.

**Context2:** With the tip plugged, Owen presses the plunger of a syringe filled with water.

**Target1:** The plunger slides noticeably inward.

**Target2:** The plunger barely budges inward.

Review: 15w / 14w; 5w / 5w. Workshop syringe baseline contrasting compressible carbon dioxide vs incompressible water; parent for passive `SM05f`.

### SM05b (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_liquid_compression` | `propane_vs_rubbing_alcohol_pump` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** With the nozzle capped, a mechanic pushes a pump handle against trapped propane.

**Context2:** With the nozzle capped, a mechanic pushes a pump handle against trapped rubbing alcohol.

**Target1:** The handle travels downward easily.

**Target2:** The handle stops almost immediately.

Review: 13w / 14w; 5w / 5w. Garage pump baseline contrasting propane gas vs liquid rubbing alcohol; parent for `SM05g`.

### SM05c (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_liquid_compression` | `air_vs_iced_tea_tube` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Nora blocks a tube spout and pushes the plunger against air.

**Context2:** At camp, Nora blocks a tube spout and pushes the plunger against iced tea.

**Target1:** The plunger yields inward steadily.

**Target2:** The plunger resists moving inward.

Review: 13w / 14w; 5w / 5w. Campsite baseline contrasting trapped air vs iced tea under plunger force.

### SM05d (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_liquid_compression` | `syringes_air_vs_vinegar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** With taped tips, Leo pushes plungers on a red syringe of air and a blue syringe of vinegar.

**Context2:** With taped tips, Leo pushes plungers on a blue syringe of air and a red syringe of vinegar.

**Target1:** The red plunger moves inward farther.

**Target2:** The blue plunger moves inward farther.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) introducing both plungers in context; parent for `SM05e`.

### SM05e (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_liquid_compression` | `syringes_air_vs_vinegar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM05d` | parent=`SM05d`)

**Context1:** With taped tips, Leo pushes plungers on a blue syringe of vinegar and a red syringe of air.

**Context2:** With taped tips, Leo pushes plungers on a red syringe of vinegar and a blue syringe of air.

**Target1:** The red plunger moves inward farther.

**Target2:** The blue plunger moves inward farther.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `SM05d`, preserving every word while naming the gas syringe second.

### SM05f (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_liquid_compression` | `carbon_dioxide_vs_water_syringe` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/16, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM05a` | parent=`SM05a`)

**Context1:** With the tip plugged, the plunger of a syringe filled with carbon dioxide is pressed by Owen.

**Context2:** With the tip plugged, the plunger of a syringe filled with water is pressed by Owen.

**Target1:** The plunger slides noticeably inward.

**Target2:** The plunger barely budges inward.

Review: 17w / 16w; 5w / 5w. Matched passive-voice twin of `SM05a` holding targets fixed.

### SM05g (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_liquid_compression` | `propane_vs_rubbing_alcohol_pump` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM05b` | parent=`SM05b`)

**Context1:** With the nozzle capped, a mechanic pushes a pump handle against trapped propane.

**Context2:** With the nozzle capped, a mechanic pushes a pump handle against trapped rubbing alcohol.

**Target1:** The handle sinks noticeably down.

**Target2:** The handle refuses to move.

Review: 13w / 14w; 5w / 5w. Matched target-synonym twin of `SM05b` holding contexts fixed.

### SM06a (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_rigid_solid_compression` | `nitrogen_vs_aluminum_cylinder` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A piston presses down inside a closed cylinder filled completely with nitrogen.

**Context2:** A piston presses down inside a closed cylinder filled completely with aluminum.

**Target1:** The piston pushes deep down the cylinder.

**Target2:** The piston stops right at the top.

Review: 12w / 12w; 7w / 7w. Direct piston-travel contrast between nitrogen gas and solid aluminum; parent for `SM06e`.

### SM06b (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_rigid_solid_compression` | `air_vs_oak_wood_pump` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with air.

**Context2:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with oak wood.

**Target1:** The handle sinks noticeably downward.

**Target2:** The handle stays locked in place.

Review: 16w / 17w; 5w / 6w. Pump-handle baseline contrasting air vs solid oak wood with zero context negation; parent for `SM06f`.

### SM06c (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_rigid_solid_compression` | `butane_vs_granite_chamber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Inside a corked tube, a plunger presses firmly against a full chamber of butane.

**Context2:** Inside a corked tube, a plunger presses firmly against a full chamber of granite.

**Target1:** The plunger squeezes the chamber smaller.

**Target2:** The plunger halts at full length.

Review: 14w / 14w; 6w / 6w. Contrasts compressible butane gas vs incompressible solid granite under plunger pressure.

### SM06d (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_rigid_solid_compression` | `cylinders_oxygen_vs_steel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pushing pistons into bolted cylinders, the tan cylinder holds steel and the gray cylinder holds oxygen.

**Context2:** Pushing pistons into bolted cylinders, the gray cylinder holds steel and the tan cylinder holds oxygen.

**Target1:** The gray piston travels inward farther.

**Target2:** The tan piston travels inward farther.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) querying the second-mentioned gas cylinder's piston; parent for `SM06g`.

### SM06e (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_rigid_solid_compression` | `nitrogen_vs_aluminum_cylinder` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM06a` | parent=`SM06a`)

**Context1:** A piston drives downward inside a sealed cylinder packed full of nitrogen.

**Context2:** A piston drives downward inside a sealed cylinder packed full of aluminum.

**Target1:** The piston pushes deep down the cylinder.

**Target2:** The piston stops right at the top.

Review: 12w / 12w; 7w / 7w. Matched synonym-predicate twin of `SM06a` holding targets fixed.

### SM06f (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_rigid_solid_compression` | `air_vs_oak_wood_pump` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:7/7 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM06b` | parent=`SM06b`)

**Context1:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with air.

**Context2:** With the outlet blocked, Maya pushes the handle of a pump barrel filled completely with oak wood.

**Target1:** The handle does not stay stuck upright.

**Target2:** The handle does not sink down noticeably.

Review: 16w / 17w; 7w / 7w. Matched negated-target twin of `SM06b` with zero negation in contexts.

### SM06g (skill=`compressibility_and_bulk_yield` | sub=`gas_vs_rigid_solid_compression` | `cylinders_oxygen_vs_steel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM06d` | parent=`SM06d`)

**Context1:** Pushing pistons into bolted cylinders, the tan cylinder holds steel and the gray cylinder holds oxygen.

**Context2:** Pushing pistons into bolted cylinders, the gray cylinder holds steel and the tan cylinder holds oxygen.

**Target1:** The tan piston stops right away.

**Target2:** The gray piston stops right away.

Review: 16w / 16w; 6w / 6w. Matched target-polarity converse of `SM06d` querying the solid-filled cylinder's piston on identical contexts.

### SM07a (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `breath_vs_milk_thin_bottle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tara screws the lid on a thin bottle filled completely with breath and squeezes it.

**Context2:** Tara screws the lid on a thin bottle filled completely with milk and squeezes it.

**Target1:** The bottle flexes inward easily.

**Target2:** The bottle stays firm and resists.

Review: 15w / 15w; 5w / 6w. Household thin-bottle squeeze contrasting compressible breath vs incompressible milk; parent for `SM07e`.

### SM07b (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `helium_vs_water_beach_ball` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sam twists shut a thin beach ball filled completely with helium and hugs it against his chest.

**Context2:** Sam twists shut a thin beach ball filled completely with water and hugs it against his chest.

**Target1:** The ball dents inward easily.

**Target2:** The ball feels firm and unyielding.

Review: 17w / 17w; 5w / 6w. Spherical thin-vessel compression contrasting helium vs water with zero context negation; parent for `SM07f`.

### SM07c (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `air_vs_black_coffee_thin_jug` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Ben corks a thin plastic jug filled completely with air and presses both sides.

**Context2:** At camp, Ben corks a thin plastic jug filled completely with black coffee and presses both sides.

**Target1:** The jug crushes inward noticeably.

**Target2:** The jug resists bending inward.

Review: 16w / 17w; 5w / 5w. Campsite thin-jug compression contrasting air vs black coffee; parent for past-tense `SM07g`.

### SM07d (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `bottles_nitrogen_vs_chocolate_milk_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Clamped while capped full, the green thin bottle holds nitrogen and the gold thin bottle holds chocolate milk.

**Context2:** Clamped while capped full, the gold thin bottle holds nitrogen and the green thin bottle holds chocolate milk.

**Target1:** The green bottle buckles inward.

**Target2:** The gold bottle buckles inward.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`green` ↔ `gold`) contrasting nitrogen vs chocolate milk in capped thin bottles; parent for `SM07h`.

### SM07e (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `breath_vs_milk_thin_bottle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM07a` | parent=`SM07a`)

**Context1:** Tara seals a thin plastic bottle full to the brim with breath and presses its sides.

**Context2:** Tara seals a thin plastic bottle full to the brim with milk and presses its sides.

**Target1:** The bottle flexes inward easily.

**Target2:** The bottle stays firm and resists.

Review: 16w / 16w; 5w / 6w. Matched synonym-predicate twin of `SM07a` holding targets fixed.

### SM07f (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `helium_vs_water_beach_ball` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM07b` | parent=`SM07b`)

**Context1:** Sam twists shut a thin beach ball filled completely with helium and hugs it against his chest.

**Context2:** Sam twists shut a thin beach ball filled completely with water and hugs it against his chest.

**Target1:** The ball does not stay rigid.

**Target2:** The ball does not dent inward.

Review: 17w / 17w; 6w / 6w. Matched negated-target twin of `SM07b` with zero negation in contexts.

### SM07g (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `air_vs_black_coffee_thin_jug` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:5/5 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM07c` | parent=`SM07c`)

**Context1:** At camp, Ben corked a thin plastic jug filled completely with air and pressed both sides.

**Context2:** At camp, Ben corked a thin plastic jug filled completely with black coffee and pressed both sides.

**Target1:** The jug crushed inward noticeably.

**Target2:** The jug resisted bending inward.

Review: 16w / 17w; 5w / 5w. Matched past-tense twin of `SM07c`.

### SM07h (skill=`compressibility_and_bulk_yield` | sub=`squeezing_sealed_flexible_vessels` | `bottles_nitrogen_vs_chocolate_milk_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM07d` | parent=`SM07d`)

**Context1:** Clamped while capped full, the green thin bottle holds nitrogen and the gold thin bottle holds chocolate milk.

**Context2:** Clamped while capped full, the gold thin bottle holds nitrogen and the green thin bottle holds chocolate milk.

**Target1:** The gold bottle stays firm and resists.

**Target2:** The green bottle stays firm and resists.

Review: 18w / 18w; 7w / 7w. Matched target-polarity converse of `SM07d` querying the liquid-filled bottle on identical contexts.

### SM08a (skill=`compressibility_and_bulk_yield` | sub=`reverse_state_from_compression` | `sealed_syringe_fluid_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it sinks halfway in.

**Context2:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it refuses to budge.

**Target1:** The eyedropper holds a gas.

**Target2:** The eyedropper holds a liquid.

Review: 17w / 17w; 5w / 5w. Anonymous-substance reverse diagnostic using `"fluid-filled"` to rule out solids; parent for `SM08f`.

### SM08b (skill=`compressibility_and_bulk_yield` | sub=`reverse_state_from_compression` | `thin_bottle_squeeze_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Screwed shut completely full, a thin plastic bottle gives way under a tight grip.

**Context2:** Screwed shut completely full, a thin plastic bottle stays rigid under a tight grip.

**Target1:** The bottle contains air.

**Target2:** The bottle contains cranberry juice.

Review: 14w / 14w; 4w / 5w. Reverse substance identification omitting `"gas"`/`"liquid"` from targets; parent for past-tense `SM08g`.

### SM08c (skill=`compressibility_and_bulk_yield` | sub=`reverse_state_from_compression` | `capped_pump_fluid_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** With the outlet shut, a fluid-filled pump handle sinks partway down under firm hand pressure.

**Context2:** With the outlet shut, a fluid-filled pump handle stops rigid right away under firm hand pressure.

**Target1:** The pump encloses a gas.

**Target2:** The pump encloses a liquid.

Review: 15w / 16w; 5w / 5w. Anonymous-substance reverse diagnostic on a shut fluid-filled pump barrel.

### SM08d (skill=`compressibility_and_bulk_yield` | sub=`reverse_state_from_compression` | `syringes_compression_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Pressed with tips stoppered, the brown syringe's fluid compresses inward while the gray syringe's fluid refuses to budge.

**Context2:** Pressed with tips stoppered, the gray syringe's fluid compresses inward while the brown syringe's fluid refuses to budge.

**Target1:** The brown syringe traps a gas.

**Target2:** The gray syringe traps a gas.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `SM08e`.

### SM08e (skill=`compressibility_and_bulk_yield` | sub=`reverse_state_from_compression` | `syringes_compression_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`SM08d` | parent=`SM08d`)

**Context1:** Pressed with tips stoppered, the gray syringe's fluid refuses to budge while the brown syringe's fluid compresses inward.

**Context2:** Pressed with tips stoppered, the brown syringe's fluid refuses to budge while the gray syringe's fluid compresses inward.

**Target1:** The brown syringe traps a gas.

**Target2:** The gray syringe traps a gas.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `SM08d`, preserving every word while naming the gas syringe second.

### SM08f (skill=`compressibility_and_bulk_yield` | sub=`reverse_state_from_compression` | `sealed_syringe_fluid_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`SM08a` | parent=`SM08a`)

**Context1:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it sinks halfway in.

**Context2:** Holding a thumb over the tip, Leo pinches a fluid-filled eyedropper bulb and it refuses to budge.

**Target1:** A gas fills the eyedropper.

**Target2:** A liquid fills the eyedropper.

Review: 17w / 17w; 5w / 5w. Matched target-synonym twin of `SM08a` holding contexts fixed.

### SM08g (skill=`compressibility_and_bulk_yield` | sub=`reverse_state_from_compression` | `thin_bottle_squeeze_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/5 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM08b` | parent=`SM08b`)

**Context1:** Screwed shut completely full, a thin plastic bottle gave way under a tight grip.

**Context2:** Screwed shut completely full, a thin plastic bottle stayed rigid under a tight grip.

**Target1:** The bottle contained air.

**Target2:** The bottle contained cranberry juice.

Review: 14w / 14w; 4w / 5w. Matched past-tense twin of `SM08b`.

### SM09a (skill=`trapped_gas_and_space_filling` | sub=`inverted_vessel_blocks_liquid_entry` | `cup_intact_vs_vented_tub` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya pushes an upside-down cup with an intact base straight into water.

**Context2:** Maya pushes an upside-down cup with a small hole straight into water.

**Target1:** Trapped air blocks incoming water.

**Target2:** Water floods inside right away.

Review: 12w / 12w; 5w / 5w. Concise household baseline contrasting intact base vs small hole on inverted cup; parent for passive `SM09f`.

### SM09b (skill=`trapped_gas_and_space_filling` | sub=`inverted_vessel_blocks_liquid_entry` | `bucket_intact_vs_punctured_pond` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a pond, Leo presses an intact inverted bucket straight below the surface.

**Context2:** In a pond, Leo presses a punctured inverted bucket straight below the surface.

**Target1:** Enclosed air occupies the bucket.

**Target2:** Pond water fills the bucket.

Review: 13w / 13w; 5w / 5w. Outdoors baseline contrasting intact vs punctured inverted bucket; parent for `SM09g`.

### SM09c (skill=`trapped_gas_and_space_filling` | sub=`inverted_vessel_blocks_liquid_entry` | `jar_unbroken_vs_cracked_oil` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen lowers an unbroken inverted jar filled with nitrogen straight into cooking oil.

**Context2:** Owen lowers a cracked inverted jar filled with nitrogen straight into cooking oil.

**Target1:** Nitrogen resists incoming oil.

**Target2:** Oil surges upward inside.

Review: 13w / 13w; 4w / 4w. Workshop baseline testing trapped nitrogen against cooking oil in unbroken vs cracked inverted jar.

### SM09d (skill=`trapped_gas_and_space_filling` | sub=`inverted_vessel_blocks_liquid_entry` | `jars_sealed_vs_drilled_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Dunked straight upside down in water, the red jar is unbroken and the blue jar is drilled.

**Context2:** Dunked straight upside down in water, the blue jar is unbroken and the red jar is drilled.

**Target1:** Water fills the blue jar.

**Target2:** Water fills the red jar.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting unbroken vs drilled inverted jars; parent for `SM09e`.

### SM09e (skill=`trapped_gas_and_space_filling` | sub=`inverted_vessel_blocks_liquid_entry` | `jars_sealed_vs_drilled_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM09d` | parent=`SM09d`)

**Context1:** Dunked straight upside down in water, the blue jar is drilled and the red jar is unbroken.

**Context2:** Dunked straight upside down in water, the red jar is drilled and the blue jar is unbroken.

**Target1:** Water fills the blue jar.

**Target2:** Water fills the red jar.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `SM09d`, preserving every word while naming the drilled jar first.

### SM09f (skill=`trapped_gas_and_space_filling` | sub=`inverted_vessel_blocks_liquid_entry` | `cup_intact_vs_vented_tub` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM09a` | parent=`SM09a`)

**Context1:** An upside-down cup with an intact base is pushed straight into water by Maya.

**Context2:** An upside-down cup with a small hole is pushed straight into water by Maya.

**Target1:** Trapped air blocks incoming water.

**Target2:** Water floods inside right away.

Review: 14w / 14w; 5w / 5w. Matched passive-voice twin of `SM09a` holding targets fixed.

### SM09g (skill=`trapped_gas_and_space_filling` | sub=`inverted_vessel_blocks_liquid_entry` | `bucket_intact_vs_punctured_pond` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM09b` | parent=`SM09b`)

**Context1:** In a pond, Leo presses an intact inverted bucket straight below the surface.

**Context2:** In a pond, Leo presses a punctured inverted bucket straight below the surface.

**Target1:** Trapped air claims the space.

**Target2:** Water rushes in to replace air.

Review: 13w / 13w; 5w / 6w. Matched target-synonym twin of `SM09b` holding contexts fixed.

### SM10a (skill=`trapped_gas_and_space_filling` | sub=`trapped_gas_blocks_inflow_and_expansion` | `funnel_sealed_vs_loose_vinegar` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen tapes a funnel tight in a bottle and pours vinegar.

**Context2:** Owen rests a funnel loosely in a bottle and pours vinegar.

**Target1:** Trapped air stalls drainage.

**Target2:** Vinegar drains smoothly downward.

Review: 11w / 11w; 4w / 4w. Concise funnel-in-bottle baseline with zero `"air"` cue in contexts; parent for `SM10e`.

### SM10b (skill=`trapped_gas_and_space_filling` | sub=`trapped_gas_blocks_inflow_and_expansion` | `balloon_intact_vs_punctured_bottle` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Nora blows breath into a balloon stretched inside an intact bottle.

**Context2:** Nora blows breath into a balloon stretched inside a punctured bottle.

**Target1:** Trapped air resists the balloon.

**Target2:** The balloon swells easily inside.

Review: 11w / 11w; 5w / 5w. Classic balloon-in-bottle space-filling baseline with zero context negation; parent for `SM10f`.

### SM10c (skill=`trapped_gas_and_space_filling` | sub=`trapped_gas_blocks_inflow_and_expansion` | `juice_can_spout_vs_vent` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Tara tilts a full apple juice can with only a narrow spout.

**Context2:** At camp, Tara tilts a full apple juice can with a spout and top vent.

**Target1:** The juice glugs and stalls.

**Target2:** The juice pours steadily out.

Review: 14w / 15w; 5w / 5w. Tests air-replacement space requirement when draining a full can with vs without a top vent.

### SM10d (skill=`trapped_gas_and_space_filling` | sub=`trapped_gas_blocks_inflow_and_expansion` | `bottles_funnel_intact_vs_vented_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** With funnels taped tight for motor oil, the tan bottle is intact and the gray bottle has a pinhole.

**Context2:** With funnels taped tight for motor oil, the gray bottle is intact and the tan bottle has a pinhole.

**Target1:** Oil enters the gray bottle freely.

**Target2:** Oil enters the tan bottle freely.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting intact vs pinhole oil bottles; parent for `SM10g`.

### SM10e (skill=`trapped_gas_and_space_filling` | sub=`trapped_gas_blocks_inflow_and_expansion` | `funnel_sealed_vs_loose_vinegar` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM10a` | parent=`SM10a`)

**Context1:** Owen wedges a funnel tightly into a bottle neck and adds vinegar.

**Context2:** Owen sets a funnel loosely into a bottle neck and adds vinegar.

**Target1:** Trapped air stalls drainage.

**Target2:** Vinegar drains smoothly downward.

Review: 12w / 12w; 4w / 4w. Matched synonym-predicate twin of `SM10a` holding targets fixed.

### SM10f (skill=`trapped_gas_and_space_filling` | sub=`trapped_gas_blocks_inflow_and_expansion` | `balloon_intact_vs_punctured_bottle` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM10b` | parent=`SM10b`)

**Context1:** Nora blows breath into a balloon stretched inside an intact bottle.

**Context2:** Nora blows breath into a balloon stretched inside a punctured bottle.

**Target1:** The balloon does not swell easily.

**Target2:** Trapped air does not block expansion.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `SM10b` with zero negation in contexts.

### SM10g (skill=`trapped_gas_and_space_filling` | sub=`trapped_gas_blocks_inflow_and_expansion` | `bottles_funnel_intact_vs_vented_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM10d` | parent=`SM10d`)

**Context1:** With funnels taped tight for motor oil, the tan bottle is intact and the gray bottle has a pinhole.

**Context2:** With funnels taped tight for motor oil, the gray bottle is intact and the tan bottle has a pinhole.

**Target1:** Oil backs up above the tan bottle.

**Target2:** Oil backs up above the gray bottle.

Review: 19w / 19w; 7w / 7w. Matched target-polarity converse of `SM10d` querying the intact stalled bottle on identical contexts.

### SM11a (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `bag_zipped_vs_unzipped_air` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Ben presses a zipped plastic bag filled with air between both palms.

**Context2:** Ben presses an unzipped plastic bag filled with air between both palms.

**Target1:** The bag pushes firmly back.

**Target2:** The bag goes completely limp.

Review: 12w / 12w; 5w / 5w. Concise household baseline contrasting zipped vs unzipped air-filled bag; parent for `SM11e`.

### SM11b (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `air_mattress_plugged_vs_open_valve` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Tara closes a full air mattress valve and kneels on top.

**Context2:** Tara opens a full air mattress valve and kneels on top.

**Target1:** The mattress supports her knees.

**Target2:** The mattress collapses flat underneath.

Review: 11w / 11w; 5w / 5w. Closed vs open mattress valve baseline with zero context negation; parent for `SM11f`.

### SM11c (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `packing_pillow_intact_vs_slit_nitrogen` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** A carton rests on an intact packing pillow filled with nitrogen.

**Context2:** A carton rests on a slit packing pillow filled with nitrogen.

**Target1:** The pillow cushions the carton.

**Target2:** The pillow deflates under load.

Review: 11w / 11w; 5w / 5w. Shipping baseline contrasting intact vs slit nitrogen packing pillow; parent for past-tense `SM11g`.

### SM11d (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `pads_plugged_vs_open_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Pressed beneath a pack, both pads hold air: the green pad is shut and the gold pad is open.

**Context2:** Pressed beneath a pack, both pads hold air: the gold pad is shut and the green pad is open.

**Target1:** The gold pad loses its air.

**Target2:** The green pad loses its air.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting shut vs open camp air pads; parent for `SM11h`.

### SM11e (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `bag_zipped_vs_unzipped_air` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM11a` | parent=`SM11a`)

**Context1:** Ben squeezes a closed plastic bag full of air between his hands.

**Context2:** Ben squeezes an unsealed plastic bag full of air between his hands.

**Target1:** The bag pushes firmly back.

**Target2:** The bag goes completely limp.

Review: 12w / 12w; 5w / 5w. Matched synonym-predicate twin of `SM11a` holding targets fixed.

### SM11f (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `air_mattress_plugged_vs_open_valve` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM11b` | parent=`SM11b`)

**Context1:** Tara closes a full air mattress valve and kneels on top.

**Context2:** Tara opens a full air mattress valve and kneels on top.

**Target1:** The mattress does not collapse flat.

**Target2:** The mattress does not support her.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `SM11b` with zero negation in contexts.

### SM11g (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `packing_pillow_intact_vs_slit_nitrogen` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM11c` | parent=`SM11c`)

**Context1:** A carton rested on an intact packing pillow filled with nitrogen.

**Context2:** A carton rested on a slit packing pillow filled with nitrogen.

**Target1:** The pillow cushioned the carton.

**Target2:** The pillow deflated under load.

Review: 11w / 11w; 5w / 5w. Matched past-tense twin of `SM11c`.

### SM11h (skill=`trapped_gas_and_space_filling` | sub=`sealed_vs_vented_gas_volume_support` | `pads_plugged_vs_open_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM11d` | parent=`SM11d`)

**Context1:** Pressed beneath a pack, both pads hold air: the green pad is shut and the gold pad is open.

**Context2:** Pressed beneath a pack, both pads hold air: the gold pad is shut and the green pad is open.

**Target1:** The green pad stays inflated.

**Target2:** The gold pad stays inflated.

Review: 19w / 19w; 5w / 5w. Matched target-polarity converse of `SM11d` querying the shut pad on identical contexts.

### SM12a (skill=`trapped_gas_and_space_filling` | sub=`reverse_seal_or_vent_from_gas_space` | `inverted_cup_tissue_reverse` | design=`outcome_swap__seal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pushed straight underwater, an inverted cup keeps a taped tissue dry.

**Context2:** Pushed straight underwater, an inverted cup floods and soaks a taped tissue.

**Target1:** The cup base stays intact.

**Target2:** A pinhole vents the base.

Review: 11w / 12w; 5w / 5w. Concise reverse diagnostic on inverted cup and tissue; parent for `SM12f`.

### SM12b (skill=`trapped_gas_and_space_filling` | sub=`reverse_seal_or_vent_from_gas_space` | `air_cushion_collapse_reverse` | design=`outcome_swap__seal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Pressed firmly, a bike tire stays firm and pushes back.

**Context2:** Pressed firmly, a bike tire sags right to the rim.

**Target1:** Its valve remains shut tight.

**Target2:** Air leaks through an opening.

Review: 10w / 10w; 5w / 5w. Concise reverse diagnostic on bike tire valve seal vs leak; parent for past-tense `SM12g`.

### SM12c (skill=`trapped_gas_and_space_filling` | sub=`reverse_seal_or_vent_from_gas_space` | `bottle_balloon_inflation_reverse` | design=`outcome_swap__seal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Stretched inside a bottle, a balloon barely inflates when Sam blows breath into it.

**Context2:** Stretched inside a bottle, a balloon swells large when Sam blows breath into it.

**Target1:** The bottle traps air inside.

**Target2:** A hole lets air escape.

Review: 14w / 14w; 5w / 5w. Reverse diagnostic inferring intact vs vented bottle from balloon expansion.

### SM12d (skill=`trapped_gas_and_space_filling` | sub=`reverse_seal_or_vent_from_gas_space` | `pouches_air_leak_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Pinned under a boot, the brown air pouch goes limp while the gray air pouch resists firmly.

**Context2:** Pinned under a boot, the gray air pouch goes limp while the brown air pouch resists firmly.

**Target1:** The brown pouch leaks air.

**Target2:** The gray pouch leaks air.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) reverse diagnostic; parent for `SM12e`.

### SM12e (skill=`trapped_gas_and_space_filling` | sub=`reverse_seal_or_vent_from_gas_space` | `pouches_air_leak_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM12d` | parent=`SM12d`)

**Context1:** Pinned under a boot, the gray air pouch resists firmly while the brown air pouch goes limp.

**Context2:** Pinned under a boot, the brown air pouch resists firmly while the gray air pouch goes limp.

**Target1:** The brown pouch leaks air.

**Target2:** The gray pouch leaks air.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `SM12d`, preserving every word while naming the leaking pouch second.

### SM12f (skill=`trapped_gas_and_space_filling` | sub=`reverse_seal_or_vent_from_gas_space` | `inverted_cup_tissue_reverse` | design=`outcome_swap__seal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM12a` | parent=`SM12a`)

**Context1:** Pushed straight underwater, an inverted cup keeps a taped tissue dry.

**Context2:** Pushed straight underwater, an inverted cup floods and soaks a taped tissue.

**Target1:** The cup traps air inside.

**Target2:** Air exits through a hole.

Review: 11w / 12w; 5w / 5w. Matched target-synonym twin of `SM12a` holding contexts fixed.

### SM12g (skill=`trapped_gas_and_space_filling` | sub=`reverse_seal_or_vent_from_gas_space` | `air_cushion_collapse_reverse` | design=`outcome_swap__seal_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM12b` | parent=`SM12b`)

**Context1:** Pressed firmly, a bike tire stayed firm and pushed back.

**Context2:** Pressed firmly, a bike tire sagged right to the rim.

**Target1:** Its valve remained shut tight.

**Target2:** Air leaked through an opening.

Review: 10w / 10w; 5w / 5w. Matched past-tense twin of `SM12b`.

### SM13a (skill=`granular_vs_liquid_and_solid` | sub=`piling_mound_vs_leveling_flat` | `dry_sand_vs_water_board` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Eli tips a cup of dry sand onto a level board.

**Context2:** Eli tips a cup of water onto a level board.

**Target1:** A peaked mound builds upward.

**Target2:** A flat sheet spreads outward.

Review: 11w / 10w; 5w / 5w. Concise outdoors baseline contrasting dry sand piling vs water spreading; parent for passive `SM13f`.

### SM13b (skill=`granular_vs_liquid_and_solid` | sub=`piling_mound_vs_leveling_flat` | `cornmeal_vs_milk_counter` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya empties a scoop of cornmeal onto a level counter.

**Context2:** Maya empties a scoop of milk onto a level counter.

**Target1:** The load heaps into a ridge.

**Target2:** The load runs across the surface.

Review: 10w / 10w; 6w / 6w. Household baseline contrasting granular cornmeal vs liquid milk; parent for `SM13g`.

### SM13c (skill=`granular_vs_liquid_and_solid` | sub=`piling_mound_vs_leveling_flat` | `gravel_vs_motor_oil_slab` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A bucket dumps gravel onto a level pavement slab.

**Context2:** A bucket dumps motor oil onto a level pavement slab.

**Target1:** A sloped pile rises up.

**Target2:** A shallow pool widens out.

Review: 9w / 10w; 5w / 5w. Street-work baseline contrasting coarse gravel vs motor oil on level pavement.

### SM13d (skill=`granular_vs_liquid_and_solid` | sub=`piling_mound_vs_leveling_flat` | `portions_sugar_vs_apple_juice_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Dumped onto a level tray, the red portion is granulated sugar and the blue portion is apple juice.

**Context2:** Dumped onto a level tray, the blue portion is granulated sugar and the red portion is apple juice.

**Target1:** The red portion mounds upward.

**Target2:** The blue portion mounds upward.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting granulated sugar vs apple juice; parent for `SM13e`.

### SM13e (skill=`granular_vs_liquid_and_solid` | sub=`piling_mound_vs_leveling_flat` | `portions_sugar_vs_apple_juice_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM13d` | parent=`SM13d`)

**Context1:** Dumped onto a level tray, the blue portion is apple juice and the red portion is granulated sugar.

**Context2:** Dumped onto a level tray, the red portion is apple juice and the blue portion is granulated sugar.

**Target1:** The red portion mounds upward.

**Target2:** The blue portion mounds upward.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `SM13d`, preserving every word while naming the granular portion second.

### SM13f (skill=`granular_vs_liquid_and_solid` | sub=`piling_mound_vs_leveling_flat` | `dry_sand_vs_water_board` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM13a` | parent=`SM13a`)

**Context1:** A cup of dry sand is tipped onto a level board by Eli.

**Context2:** A cup of water is tipped onto a level board by Eli.

**Target1:** A peaked mound builds upward.

**Target2:** A flat sheet spreads outward.

Review: 13w / 12w; 5w / 5w. Matched passive-voice twin of `SM13a` holding targets fixed.

### SM13g (skill=`granular_vs_liquid_and_solid` | sub=`piling_mound_vs_leveling_flat` | `cornmeal_vs_milk_counter` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM13b` | parent=`SM13b`)

**Context1:** Maya empties a scoop of cornmeal onto a level counter.

**Context2:** Maya empties a scoop of milk onto a level counter.

**Target1:** The load stacks into a cone.

**Target2:** The load flows into a puddle.

Review: 10w / 10w; 6w / 6w. Matched target-synonym twin of `SM13b` holding contexts fixed.

### SM14a (skill=`granular_vs_liquid_and_solid` | sub=`sloped_surface_vs_horizontal_leveling` | `table_salt_vs_cooking_oil_jar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Rita shakes a half-full jar of table salt sideways and sets it upright.

**Context2:** Rita shakes a half-full jar of cooking oil sideways and sets it upright.

**Target1:** The top surface stays slanted.

**Target2:** The top surface levels evenly.

Review: 13w / 13w; 5w / 5w. Household baseline contrasting slanted table salt vs leveled cooking oil; parent for `SM14e`.

### SM14b (skill=`granular_vs_liquid_and_solid` | sub=`sloped_surface_vs_horizontal_leveling` | `sawdust_vs_motor_oil_bin` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker tilts a half-full bin of sawdust sideways, then sets it upright.

**Context2:** A worker tilts a half-full bin of motor oil sideways, then sets it upright.

**Target1:** The contents rest at a slope.

**Target2:** The contents settle perfectly level.

Review: 13w / 14w; 6w / 5w. Workshop baseline contrasting sawdust vs motor oil with zero context negation; parent for `SM14f`.

### SM14c (skill=`granular_vs_liquid_and_solid` | sub=`sloped_surface_vs_horizontal_leveling` | `coffee_grounds_vs_iced_tea_mug` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Leo leans a half-full mug of coffee grounds over and stands it upright.

**Context2:** At camp, Leo leans a half-full mug of iced tea over and stands it upright.

**Target1:** The top keeps a tilted angle.

**Target2:** The top evens straight across.

Review: 15w / 15w; 6w / 5w. Campsite baseline contrasting granular coffee grounds vs liquid iced tea.

### SM14d (skill=`granular_vs_liquid_and_solid` | sub=`sloped_surface_vs_horizontal_leveling` | `jars_flour_vs_vinegar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tilted half-full and set upright, the tan jar holds flour and the gray jar holds vinegar.

**Context2:** Tilted half-full and set upright, the gray jar holds flour and the tan jar holds vinegar.

**Target1:** The gray jar's surface levels out.

**Target2:** The tan jar's surface levels out.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting fine flour vs vinegar; parent for `SM14g`.

### SM14e (skill=`granular_vs_liquid_and_solid` | sub=`sloped_surface_vs_horizontal_leveling` | `table_salt_vs_cooking_oil_jar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM14a` | parent=`SM14a`)

**Context1:** Rita tilts a half-full jar of table salt sideways and stands it back up.

**Context2:** Rita tilts a half-full jar of cooking oil sideways and stands it back up.

**Target1:** The top surface stays slanted.

**Target2:** The top surface levels evenly.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `SM14a` holding targets fixed.

### SM14f (skill=`granular_vs_liquid_and_solid` | sub=`sloped_surface_vs_horizontal_leveling` | `sawdust_vs_motor_oil_bin` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/7 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM14b` | parent=`SM14b`)

**Context1:** A worker tilts a half-full bin of sawdust sideways, then sets it upright.

**Context2:** A worker tilts a half-full bin of motor oil sideways, then sets it upright.

**Target1:** The contents do not level out.

**Target2:** The contents do not hold a slope.

Review: 13w / 14w; 6w / 7w. Matched negated-target twin of `SM14b` with zero negation in contexts.

### SM14g (skill=`granular_vs_liquid_and_solid` | sub=`sloped_surface_vs_horizontal_leveling` | `jars_flour_vs_vinegar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM14d` | parent=`SM14d`)

**Context1:** Tilted half-full and set upright, the tan jar holds flour and the gray jar holds vinegar.

**Context2:** Tilted half-full and set upright, the gray jar holds flour and the tan jar holds vinegar.

**Target1:** The tan jar's surface remains tilted.

**Target2:** The gray jar's surface remains tilted.

Review: 16w / 16w; 6w / 6w. Matched target-polarity converse of `SM14d` querying the flour jar on identical contexts.

### SM15a (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `dried_beans_vs_slate_board` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen tips the dried beans out of a tin onto a level board.

**Context2:** Owen tips the slate out of a tin onto a level board.

**Target1:** Loose pieces scatter outward.

**Target2:** One intact piece lands.

Review: 13w / 12w; 4w / 4w. Matched-determiner (`the`) contrast between coarse dried beans vs single slate; parent for `SM15e`.

### SM15b (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `dry_rice_vs_brick_dish` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tara drops the dry rice into a curved dish.

**Context2:** Tara drops the brick into a curved dish.

**Target1:** The contents fill along the curve.

**Target2:** The contents keep rigid straight sides.

Review: 9w / 8w; 6w / 6w. Concise household contrast between granular dry rice vs rigid brick with zero context negation; parent for `SM15f`.

### SM15c (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `dried_lentils_vs_oak_wood_cup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ben tilts a cup holding the dried lentils slowly over a bowl.

**Context2:** Ben tilts a cup holding the oak wood slowly over a bowl.

**Target1:** Small grains trickle out steadily.

**Target2:** One solid chunk tumbles out.

Review: 12w / 12w; 5w / 5w. Contrasts steady granular pouring of dried lentils vs all-at-once tumble of oak wood; parent for `SM15g`.

### SM15d (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `bins_wood_chips_vs_steel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Emptied onto level ground, the green bin holds the wood chips and the gold bin holds the steel.

**Context2:** Emptied onto level ground, the gold bin holds the wood chips and the green bin holds the steel.

**Target1:** What leaves the green bin scatters apart.

**Target2:** What leaves the gold bin scatters apart.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`green` ↔ `gold`) contrasting coarse wood chips vs rigid steel; parent for `SM15h`.

### SM15e (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `dried_beans_vs_slate_board` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM15a` | parent=`SM15a`)

**Context1:** Owen dumps the dried beans from a box onto a level bench.

**Context2:** Owen dumps the slate from a box onto a level bench.

**Target1:** Loose pieces scatter outward.

**Target2:** One intact piece lands.

Review: 12w / 11w; 4w / 4w. Matched synonym-predicate twin of `SM15a` holding targets fixed.

### SM15f (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `dry_rice_vs_brick_dish` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM15b` | parent=`SM15b`)

**Context1:** Tara drops the dry rice into a curved dish.

**Context2:** Tara drops the brick into a curved dish.

**Target1:** The contents do not stay blocky.

**Target2:** The contents do not conform inside.

Review: 9w / 8w; 6w / 6w. Matched negated-target twin of `SM15b` with zero negation in contexts.

### SM15g (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `dried_lentils_vs_oak_wood_cup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM15c` | parent=`SM15c`)

**Context1:** Ben tilted a cup holding the dried lentils slowly over a bowl.

**Context2:** Ben tilted a cup holding the oak wood slowly over a bowl.

**Target1:** Small grains trickled out steadily.

**Target2:** One solid chunk tumbled out.

Review: 12w / 12w; 5w / 5w. Matched past-tense twin of `SM15c`.

### SM15h (skill=`granular_vs_liquid_and_solid` | sub=`granular_scattering_vs_single_rigid_solid` | `bins_wood_chips_vs_steel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM15d` | parent=`SM15d`)

**Context1:** Emptied onto level ground, the green bin holds the wood chips and the gold bin holds the steel.

**Context2:** Emptied onto level ground, the gold bin holds the wood chips and the green bin holds the steel.

**Target1:** What leaves the gold bin lands intact.

**Target2:** What leaves the green bin lands intact.

Review: 18w / 18w; 7w / 7w. Matched target-polarity converse of `SM15d` querying the rigid steel bin on identical contexts.

### SM16a (skill=`granular_vs_liquid_and_solid` | sub=`reverse_granular_from_heap_or_slope` | `tilted_jar_slope_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After Rita tilts a half-full jar and sets it upright, the top surface stays sloped.

**Context2:** After Rita tilts a half-full jar and sets it upright, the top surface settles horizontal.

**Target1:** The jar holds table salt.

**Target2:** The jar holds cooking oil.

Review: 15w / 15w; 5w / 5w. Reverse granular vs liquid diagnosis from sloped vs horizontal settling; parent for `SM16f`.

### SM16b (skill=`granular_vs_liquid_and_solid` | sub=`reverse_granular_from_heap_or_slope` | `scoop_mound_vs_puddle_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** As Sam tips a scoop onto a level bench, the load builds a peaked mound.

**Context2:** As Sam tips a scoop onto a level bench, the load spreads into a puddle.

**Target1:** The scoop carries sawdust.

**Target2:** The scoop carries vinegar.

Review: 15w / 15w; 4w / 4w. Reverse granular vs liquid diagnosis from mound vs puddle; parent for past-tense `SM16g`.

### SM16c (skill=`granular_vs_liquid_and_solid` | sub=`reverse_granular_from_heap_or_slope` | `bucket_scatter_vs_intact_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Dumped from a bucket onto level dirt, the load separates into a loose heap.

**Context2:** Dumped from a bucket onto level dirt, the load lands intact as one block.

**Target1:** The bucket contained plastic beads.

**Target2:** The bucket contained hard plastic.

Review: 14w / 14w; 5w / 5w. Same-material different-form reverse diagnostic (`plastic beads` vs `hard plastic`).

### SM16d (skill=`granular_vs_liquid_and_solid` | sub=`reverse_granular_from_heap_or_slope` | `bowls_mound_vs_level_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Shaken sideways and set upright, the brown bowl stays sloped while the gray bowl settles level.

**Context2:** Shaken sideways and set upright, the gray bowl stays sloped while the brown bowl settles level.

**Target1:** The brown bowl encloses dry grains.

**Target2:** The gray bowl encloses dry grains.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `SM16e`.

### SM16e (skill=`granular_vs_liquid_and_solid` | sub=`reverse_granular_from_heap_or_slope` | `bowls_mound_vs_level_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`SM16d` | parent=`SM16d`)

**Context1:** Shaken sideways and set upright, the gray bowl settles level while the brown bowl stays sloped.

**Context2:** Shaken sideways and set upright, the brown bowl settles level while the gray bowl stays sloped.

**Target1:** The brown bowl encloses dry grains.

**Target2:** The gray bowl encloses dry grains.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `SM16d`, preserving every word while naming the granular bowl second.

### SM16f (skill=`granular_vs_liquid_and_solid` | sub=`reverse_granular_from_heap_or_slope` | `tilted_jar_slope_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM16a` | parent=`SM16a`)

**Context1:** After Rita tilts a half-full jar and sets it upright, the top surface stays sloped.

**Context2:** After Rita tilts a half-full jar and sets it upright, the top surface settles horizontal.

**Target1:** Table salt fills the jar.

**Target2:** Cooking oil fills the jar.

Review: 15w / 15w; 5w / 5w. Matched target-synonym twin of `SM16a` holding contexts fixed.

### SM16g (skill=`granular_vs_liquid_and_solid` | sub=`reverse_granular_from_heap_or_slope` | `scoop_mound_vs_puddle_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:4/4 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM16b` | parent=`SM16b`)

**Context1:** As Sam tipped a scoop onto a level bench, the load built a peaked mound.

**Context2:** As Sam tipped a scoop onto a level bench, the load spread into a puddle.

**Target1:** The scoop carried sawdust.

**Target2:** The scoop carried vinegar.

Review: 15w / 15w; 4w / 4w. Matched past-tense twin of `SM16b`.

### SM17a (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`SM17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`SM17b`)

**Context1:** Settling on a level tray, the red portion is runny water and the blue portion is coarse gravel.

**Context2:** Settling on a level tray, the blue portion is runny water and the red portion is coarse gravel.

**Target1:** The red portion levels flat.

**Target2:** The blue portion levels flat.

Review: 18w / 18w; 5w / 5w. Grid `SM17` aligned cell (`runny` aligns with leveling, `coarse` with mounding), correct entity first; parent for `SM17e`.

### SM17b (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`SM17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`SM17a`)

**Context1:** Settling on a level tray, the red portion is thick honey and the blue portion is fine flour.

**Context2:** Settling on a level tray, the blue portion is thick honey and the red portion is fine flour.

**Target1:** The red portion levels flat.

**Target2:** The blue portion levels flat.

Review: 18w / 18w; 5w / 5w. Grid `SM17` conflicting cell (`thick` conflicts with leveling, `fine` with mounding), correct entity first; parent for `SM17f`.

### SM17c (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `cornstarch_vs_molasses_plate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zoe tips fine cornstarch onto a level plate and waits awhile.

**Context2:** Zoe tips thick molasses onto a level plate and waits awhile.

**Target1:** A mound remains heaped upright.

**Target2:** A smooth puddle spreads outward.

Review: 11w / 11w; 5w / 5w. Single-entity conflicting dissociation contrasting fine cornstarch vs thick molasses; parent for passive `SM17g`.

### SM17d (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `cocoa_powder_vs_corn_syrup_jar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tilted sideways and set upright, a half-full jar of fine cocoa powder rests briefly.

**Context2:** Tilted sideways and set upright, a half-full jar of thick corn syrup rests briefly.

**Target1:** Its surface keeps a slant.

**Target2:** Its surface settles level across.

Review: 14w / 14w; 5w / 5w. Single-entity conflicting dissociation contrasting fine cocoa powder vs thick corn syrup; parent for `SM17h`.

### SM17e (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`SM17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`SM17a` | parent=`SM17a`)

**Context1:** Settling on a level tray, the blue portion is coarse gravel and the red portion is runny water.

**Context2:** Settling on a level tray, the red portion is coarse gravel and the blue portion is runny water.

**Target1:** The red portion levels flat.

**Target2:** The blue portion levels flat.

Review: 18w / 18w; 5w / 5w. Grid `SM17` aligned mention-order twin of `SM17a`, preserving every word while naming the leveling liquid second.

### SM17f (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `tray_level_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`SM17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`SM17b` | parent=`SM17b`)

**Context1:** Settling on a level tray, the blue portion is fine flour and the red portion is thick honey.

**Context2:** Settling on a level tray, the red portion is fine flour and the blue portion is thick honey.

**Target1:** The red portion levels flat.

**Target2:** The blue portion levels flat.

Review: 18w / 18w; 5w / 5w. Grid `SM17` conflicting mention-order twin of `SM17b`, preserving every word while naming thick honey second.

### SM17g (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `cornstarch_vs_molasses_plate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM17c` | parent=`SM17c`)

**Context1:** Fine cornstarch is tipped onto a level plate and left awhile by Zoe.

**Context2:** Thick molasses is tipped onto a level plate and left awhile by Zoe.

**Target1:** A mound remains heaped upright.

**Target2:** A smooth puddle spreads outward.

Review: 13w / 13w; 5w / 5w. Matched passive-voice twin of `SM17c` holding targets fixed.

### SM17h (skill=`states_of_matter_dissociation` | sub=`viscosity_and_fineness_vs_liquid_leveling` | `cocoa_powder_vs_corn_syrup_jar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM17d` | parent=`SM17d`)

**Context1:** Shaken sideways and stood upright, a half-full jar of light cocoa powder sits briefly.

**Context2:** Shaken sideways and stood upright, a half-full jar of heavy corn syrup sits briefly.

**Target1:** Its surface keeps a slant.

**Target2:** Its surface settles level across.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `SM17d` holding targets fixed.

### SM18a (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `foam_sponge_vs_rubber_tub` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/5 | tier=`dissociation` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kira presses a dry foam sponge underwater inside a tub.

**Context2:** Kira presses a solid rubber block underwater inside a tub.

**Target1:** Air bubbles escape as volume drops.

**Target2:** Total volume stays unchanged throughout.

Review: 10w / 10w; 6w / 5w. Contrasts air-pocket expulsion in porous foam sponge vs incompressible rubber; parent for `SM18e`.

### SM18b (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `modeling_clay_vs_air_pouch_boards` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen squashes a lump of modeling clay tightly between two boards.

**Context2:** Owen squashes a knotted pouch of air tightly between two boards.

**Target1:** Shape changes while volume stays fixed.

**Target2:** Gas packs into a smaller volume.

Review: 11w / 11w; 6w / 6w. Separates shape yielding in soft solid modeling clay from gas volume compression with zero context negation; parent for `SM18f`.

### SM18c (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `cotton_ball_vs_silicone_pan` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`dissociation` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under water in a camp pan, Leo pinches a dry cotton ball tightly.

**Context2:** Under water in a camp pan, Leo pinches a silicone block tightly.

**Target1:** Bubbles rise as volume shrinks.

**Target2:** The piece keeps full volume.

Review: 13w / 12w; 5w / 5w. Contrasts air-pocket expulsion in porous cotton ball vs non-porous silicone; parent for past-tense `SM18h`.

### SM18d (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `pads_felt_vs_soft_wax_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pressed underwater, the brown pad is dry felt and the gray pad is soft wax.

**Context2:** Pressed underwater, the gray pad is dry felt and the brown pad is soft wax.

**Target1:** The brown pad releases air bubbles.

**Target2:** The gray pad releases air bubbles.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`brown` ↔ `gray`) contrasting porous felt vs non-porous soft wax; parent for `SM18g`.

### SM18e (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `foam_sponge_vs_rubber_tub` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM18a` | parent=`SM18a`)

**Context1:** Kira presses a dry foam sponge underwater inside a tub.

**Context2:** Kira presses a solid rubber block underwater inside a tub.

**Target1:** Trapped air exits as it shrinks.

**Target2:** Its bulk volume remains constant.

Review: 10w / 10w; 6w / 5w. Matched target-synonym twin of `SM18a` holding contexts fixed.

### SM18f (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `modeling_clay_vs_air_pouch_boards` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM18b` | parent=`SM18b`)

**Context1:** Owen squashes a lump of modeling clay tightly between two boards.

**Context2:** Owen squashes a knotted pouch of air tightly between two boards.

**Target1:** Total volume does not shrink smaller.

**Target2:** Total volume does not stay fixed.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `SM18b` with zero negation in contexts.

### SM18g (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `pads_felt_vs_soft_wax_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM18d` | parent=`SM18d`)

**Context1:** Pressed underwater, the brown pad is dry felt and the gray pad is soft wax.

**Context2:** Pressed underwater, the gray pad is dry felt and the brown pad is soft wax.

**Target1:** The gray pad preserves its volume.

**Target2:** The brown pad preserves its volume.

Review: 15w / 15w; 6w / 6w. Matched target-polarity converse of `SM18d` querying the non-porous soft wax pad on identical contexts.

### SM18h (skill=`states_of_matter_dissociation` | sub=`porous_air_compression_vs_solid_bulk` | `cotton_ball_vs_silicone_pan` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM18c` | parent=`SM18c`)

**Context1:** Under water in a camp pan, Leo pinched a dry cotton ball tightly.

**Context2:** Under water in a camp pan, Leo pinched a silicone block tightly.

**Target1:** Bubbles rose as volume shrank.

**Target2:** The piece kept full volume.

Review: 13w / 12w; 5w / 5w. Matched past-tense twin of `SM18c`.

### SM19a (skill=`states_of_matter_dissociation` | sub=`invisible_gas_vs_empty_space` | `empty_bottle_lid_on_vs_off` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Maya screws the lid onto an empty-looking bottle and presses its sides.

**Context2:** Maya leaves the lid off an empty-looking bottle and presses its sides.

**Target1:** Invisible air pushes back inside.

**Target2:** The sides press inward together.

Review: 12w / 12w; 5w / 5w. Tests that an empty-looking lidded bottle still traps invisible air; parent for `SM19e`.

### SM19b (skill=`states_of_matter_dissociation` | sub=`invisible_gas_vs_empty_space` | `empty_looking_funnel_intact_vs_vented` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/4 | tier=`dissociation` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Looking empty, an intact bottle has a funnel taped tight in its neck for water.

**Context2:** Looking empty, a punctured bottle has a funnel taped tight in its neck for water.

**Target1:** Invisible air stalls incoming water.

**Target2:** Water drains freely inside.

Review: 15w / 15w; 5w / 4w. Dissociates `"looking empty"` from empty space with zero context negation; parent for `SM19f`.

### SM19c (skill=`states_of_matter_dissociation` | sub=`invisible_gas_vs_empty_space` | `empty_syringe_thumb_vs_open` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/11, T:6/5 | tier=`dissociation` | setting=`street_transit` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Holding a thumb over an empty-looking syringe tip, Sam pushes the plunger down.

**Context2:** Leaving an empty-looking syringe tip open, Sam pushes the plunger down.

**Target1:** Trapped air stops the plunger midway.

**Target2:** The plunger bottoms out completely.

Review: 13w / 11w; 6w / 5w. Tests invisible air resistance in an empty-looking syringe; parent for past-tense `SM19g`.

### SM19d (skill=`states_of_matter_dissociation` | sub=`invisible_gas_vs_empty_space` | `cups_empty_looking_submerged_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Looking empty upside down in a pond, the tan cup is unbroken and the gray cup is drilled.

**Context2:** Looking empty upside down in a pond, the gray cup is unbroken and the tan cup is drilled.

**Target1:** Invisible air blocks the tan cup.

**Target2:** Invisible air blocks the gray cup.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) dissociating empty appearance from trapped air.

### SM19e (skill=`states_of_matter_dissociation` | sub=`invisible_gas_vs_empty_space` | `empty_bottle_lid_on_vs_off` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM19a` | parent=`SM19a`)

**Context1:** Maya twists the lid shut on an empty-looking bottle and grips its sides.

**Context2:** Maya keeps the lid off an empty-looking bottle and grips its sides.

**Target1:** Invisible air pushes back inside.

**Target2:** The sides press inward together.

Review: 13w / 12w; 5w / 5w. Matched synonym-predicate twin of `SM19a` holding targets fixed.

### SM19f (skill=`states_of_matter_dissociation` | sub=`invisible_gas_vs_empty_space` | `empty_looking_funnel_intact_vs_vented` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM19b` | parent=`SM19b`)

**Context1:** Looking empty, an intact bottle has a funnel taped tight in its neck for water.

**Context2:** Looking empty, a punctured bottle has a funnel taped tight in its neck for water.

**Target1:** Water does not drain freely inside.

**Target2:** Invisible air does not stall drainage.

Review: 15w / 15w; 6w / 6w. Matched negated-target twin of `SM19b` with zero negation in contexts.

### SM19g (skill=`states_of_matter_dissociation` | sub=`invisible_gas_vs_empty_space` | `empty_syringe_thumb_vs_open` | design=`seal_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/11, T:6/5 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`gas` | material_evidence=`named_substance` | matched=`SM19c` | parent=`SM19c`)

**Context1:** Holding a thumb over an empty-looking syringe tip, Sam pushed the plunger down.

**Context2:** Leaving an empty-looking syringe tip open, Sam pushed the plunger down.

**Target1:** Trapped air stopped the plunger midway.

**Target2:** The plunger bottomed out completely.

Review: 13w / 11w; 6w / 5w. Matched past-tense twin of `SM19c`.

### SM20a (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `room_disperse_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`SM20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`SM20b`)

**Context1:** Uncorked in a room, the red jar holds invisible helium and the blue jar holds thick honey.

**Context2:** Uncorked in a room, the blue jar holds invisible helium and the red jar holds thick honey.

**Target1:** The red substance disperses throughout.

**Target2:** The blue substance disperses throughout.

Review: 17w / 17w; 5w / 5w. Grid `SM20` aligned cell (`invisible` aligns with dispersing, `thick` with staying), correct entity first; parent for `SM20e`.

### SM20b (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `room_disperse_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`SM20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`SM20a`)

**Context1:** Uncorked in a room, the red jar holds dense smoke and the blue jar holds clear water.

**Context2:** Uncorked in a room, the blue jar holds dense smoke and the red jar holds clear water.

**Target1:** The red substance disperses throughout.

**Target2:** The blue substance disperses throughout.

Review: 17w / 17w; 5w / 5w. Grid `SM20` conflicting cell (`dense` conflicts with dispersing, `clear` with staying), correct entity first; parent for `SM20f`.

### SM20c (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `smoke_vs_glass_box` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Lifting a lid off a box leaves dense smoke in a still hall.

**Context2:** Lifting a lid off a box leaves clear glass in a still hall.

**Target1:** The contents drift apart freely.

**Target2:** The contents hold fixed edges.

Review: 13w / 13w; 5w / 5w. Single-entity conflicting dissociation contrasting opaque dispersing smoke vs transparent rigid glass; parent for `SM20g`.

### SM20d (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `jars_fog_vs_rubbing_alcohol_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Left open indoors, the green jar holds thick fog and the gold jar holds clear rubbing alcohol.

**Context2:** Left open indoors, the gold jar holds thick fog and the green jar holds clear rubbing alcohol.

**Target1:** The green jar empties quickly.

**Target2:** The gold jar empties quickly.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`green` ↔ `gold`) contrasting dense fog vs clear rubbing alcohol; parent for `SM20h`.

### SM20e (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `room_disperse_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`SM20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`SM20a` | parent=`SM20a`)

**Context1:** Uncorked in a room, the blue jar holds thick honey and the red jar holds invisible helium.

**Context2:** Uncorked in a room, the red jar holds thick honey and the blue jar holds invisible helium.

**Target1:** The red substance disperses throughout.

**Target2:** The blue substance disperses throughout.

Review: 17w / 17w; 5w / 5w. Grid `SM20` aligned mention-order twin of `SM20a`, preserving every word while naming helium second.

### SM20f (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `room_disperse_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`SM20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`SM20b` | parent=`SM20b`)

**Context1:** Uncorked in a room, the blue jar holds clear water and the red jar holds dense smoke.

**Context2:** Uncorked in a room, the red jar holds clear water and the blue jar holds dense smoke.

**Target1:** The red substance disperses throughout.

**Target2:** The blue substance disperses throughout.

Review: 17w / 17w; 5w / 5w. Grid `SM20` conflicting mention-order twin of `SM20b`, preserving every word while naming dense smoke second.

### SM20g (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `smoke_vs_glass_box` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM20c` | parent=`SM20c`)

**Context1:** Lifting a lid off a box leaves dense smoke in a still hall.

**Context2:** Lifting a lid off a box leaves clear glass in a still hall.

**Target1:** The contents scatter into thin air.

**Target2:** The contents keep their rigid form.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `SM20c` holding contexts fixed.

### SM20h (skill=`states_of_matter_dissociation` | sub=`visibility_cue_vs_state_behavior` | `jars_fog_vs_rubbing_alcohol_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`SM20d` | parent=`SM20d`)

**Context1:** Left open indoors, the green jar holds thick fog and the gold jar holds clear rubbing alcohol.

**Context2:** Left open indoors, the gold jar holds thick fog and the green jar holds clear rubbing alcohol.

**Target1:** The gold jar retains its contents.

**Target2:** The green jar retains its contents.

Review: 17w / 17w; 6w / 6w. Matched target-polarity converse of `SM20d` querying the rubbing alcohol jar on identical contexts.
