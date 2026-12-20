# Thermal conduction and heat response family draft — v0.1 (150 pairs: 96 core + 54 matched controls; 2 grids)

Design draft for `thermal_conduction_and_heat_response`, Family 3 of 5 planned families in `material_dynamics_pilot` (`flow_pouring_and_clogging`, `mixing_dissolving_and_settling`, `thermal_conduction_and_heat_response`, `drying_curing_and_environmental_aging`, `combustion_charring_and_fire_resistance`).

- **Weighting:** `domain (material_dynamics) -> family (thermal_conduction_and_heat_response) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **material-specific thermal conduction along handles, mats, walls, and rods**, **conductive cooling and contact melting at matched starting temperatures**, **material-specific softening, melting, and heat resistance**, and **thermal material cue dissociations** across everyday materials from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No generic thermal interactions already in `physical_interactions_pilot/thermal_interactions`:** Exclude generic heat-flow direction (`hot` to `cold`), covered/lidded/wrapped thermal barriers (`covered` vs. `open`), convection/airflow, radiation/proximity, generic water/ice phase changes, rubbing heat, and portion volume/surface area. Hold geometry, thickness, enclosure, and heat source matched while varying the material.
  - **No open flames on wood/plastic/cloth** in conduction scenes so Skill 1 stays strictly separated from combustion and charring in Family 5.
  - **No dangling comparatives (`longer`, `faster`, `hotter`) on single-object items** — reserve comparatives for two-object `role_swap` and grid contrasts.
- **Scene minimalism & length caps:** Default to **1 material/object + 1 tool/environment** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"`, `"alike"`, or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `solid_thermal_conduction_and_handles` | `hot_pot_and_tool_handles`, `heat_passing_through_mats_and_walls`, `conduction_along_heated_rods_and_plates`, `reverse_thermal_conductor_diagnosis` | Drafted | `TC01a–TC04i` | 37 (24 core + 13 ctrl) |
| `conductive_cooling_and_contact_melt` | `room_temp_contact_feel`, `room_temp_contact_melting_of_ice`, `conductive_cooling_of_hot_food_and_drinks`, `reverse_conductive_cooling_and_melt_diagnosis` | Drafted | `TC05a–TC08i` | 37 (24 core + 13 ctrl) |
| `material_softening_melting_and_heat_resistance` | `gentle_warmth_melting_vs_heat_stable_solids`, `hot_pan_and_oven_softening_vs_heatproof_tools`, `room_temp_resolidifying_vs_staying_liquid`, `reverse_melting_and_heat_resistance_diagnosis` | Drafted | `TC09a–TC12i` | 37 (24 core + 13 ctrl) |
| `thermal_material_dissociation` | `thickness_vs_material_conductivity`, `cold_feel_metal_vs_fast_ice_melting`, `rigid_hard_vs_flexible_heat_resistance`, `glossy_shine_vs_true_thermal_conduction` | Drafted | `TC13a–TC16j` | 39 (24 core + 15 ctrl; 2 grids) |
| **Total** | **16 sub-scenarios drafted** | **Drafted** | **`TC01a–TC16j`** | **150 (96 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (52 base + 2 grid-supplement = 54 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (8 base + 2 grid supplement):** `TC01f↔TC01g`, `TC04f↔TC04g`, `TC05f↔TC05g`, `TC08f↔TC08g`, `TC09f↔TC09g`, `TC12f↔TC12g`, `TC13a↔TC13g`, `TC13b↔TC13h`, `TC16a↔TC16g` *(supplement)*, `TC16b↔TC16h` *(supplement)*
- **`context_voice=passive` (4):** `TC01a↔TC01h`, `TC05a↔TC05h`, `TC09a↔TC09h`, `TC13c↔TC13i`
- **`synonym_predicate` (8):** `TC02a↔TC02g`, `TC03a↔TC03g`, `TC06a↔TC06g`, `TC07a↔TC07g`, `TC10a↔TC10g`, `TC11a↔TC11g`, `TC13d↔TC13j`, `TC15a↔TC15g`
- **`target_synonym` (8):** `TC01b↔TC01i`, `TC04a↔TC04h`, `TC05b↔TC05i`, `TC08a↔TC08h`, `TC09b↔TC09i`, `TC12a↔TC12h`, `TC14a↔TC14g`, `TC16c↔TC16i`
- **`target_form=negated` (8, zero context negation):** `TC02b↔TC02h`, `TC03b↔TC03h`, `TC06b↔TC06h`, `TC07b↔TC07h`, `TC10b↔TC10h`, `TC11b↔TC11h`, `TC14b↔TC14h`, `TC15b↔TC15h`
- **`target_polarity=converse` (8):** `TC02f↔TC02i`, `TC03f↔TC03j`, `TC06f↔TC06i`, `TC07f↔TC07j`, `TC10f↔TC10i`, `TC11f↔TC11j`, `TC14f↔TC14i`, `TC16f↔TC16j`
- **`tense=past` (8):** `TC03c↔TC03i`, `TC04b↔TC04i`, `TC07c↔TC07i`, `TC08b↔TC08i`, `TC11c↔TC11i`, `TC12b↔TC12i`, `TC14c↔TC14j`, `TC15c↔TC15i`
- **Strict 2×2 dissociation grids (2):** `TC13` (`TC13a/b/g/h`, `cue_alignment × mention_order`), `TC16` (`TC16a/b/g/h`, `cue_alignment × mention_order`)

---

## Skill 1: `solid_thermal_conduction_and_handles` (`TC01a–TC04i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests whether heat travels quickly through metal handles, pads, walls, and rods (`steel`, `copper`, `aluminum`, `iron`, `brass`, `aluminum foil`) when heated by boiling water, hot soup, a hot kettle, or a hot plate, while matched-thickness insulating materials (`oak wood`, `silicone`, `rubber`, `hard plastic`, `ceramic`, `cotton cloth`, `felt`, `leather`, `cardboard`, `foam sponge`, `brick`) keep the unheated side cool, plus reverse diagnosis of material or conductivity.*

### Sub-scenario 1.1: `hot_pot_and_tool_handles` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Metal spoons, skimmers, ladles, and kettle handles in boiling liquid or over hot coals heat up quickly along the handle, while matched handles of wood, silicone, rubber, hard plastic, or ceramic stay cool enough to hold.*

### TC01a (`hot_pot_and_tool_handles` | `pot_spoon_steel_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** On a hot stove, Maya leaves a steel spoon inside a boiling pot.
- **C2:** On a hot stove, Maya leaves an oak wood spoon inside a boiling pot.
- **T1:** The spoon handle turns painfully hot.
- **T2:** The spoon handle stays comfortably cool.
- **Notes:** 13w / 14w; 6w / 6w. Household stove contrast between steel vs oak wood spoon handle; parent for passive `TC01h`.

### TC01b (`hot_pot_and_tool_handles` | `campfire_kettle_aluminum_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Above hot campfire coals, Owen sets a kettle with an aluminum handle.
- **C2:** Above hot campfire coals, Owen sets a kettle with a silicone handle.
- **T1:** The kettle handle heats rapidly.
- **T2:** The kettle handle remains safe.
- **Notes:** 12w / 12w; 5w / 5w. Campfire kettle contrast between aluminum vs silicone handle; parent for `TC01i`.

### TC01c (`hot_pot_and_tool_handles` | `burner_pan_iron_vs_rubber` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A smith rests a pan with an iron handle over a hot burner.
- **C2:** A smith rests a pan with a rubber handle over a hot burner.
- **T1:** The pan handle scorches bare fingers.
- **T2:** The pan handle spares bare fingers.
- **Notes:** 13w / 13w; 6w / 6w. Workshop burner contrast between iron vs rubber pan handle.

### TC01d (`hot_pot_and_tool_handles` | `cocoa_stirrer_copper_vs_plastic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a rink stand, Mia dips a copper stirrer into hot cocoa.
- **C2:** At a rink stand, Mia dips a hard plastic stirrer into hot cocoa.
- **T1:** The stirrer handle feels searing.
- **T2:** The stirrer handle feels cool.
- **Notes:** 12w / 13w; 5w / 5w. Rink-stand hot cocoa contrast between copper vs hard plastic stirrer.

### TC01e (`hot_pot_and_tool_handles` | `broth_skimmer_aluminum_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A street vendor steeps an aluminum skimmer inside boiling broth.
- **C2:** A street vendor steeps a ceramic skimmer inside boiling broth.
- **T1:** The skimmer handle absorbs fierce heat.
- **T2:** The skimmer handle resists fierce heat.
- **Notes:** 10w / 10w; 6w / 6w. Street-cart broth contrast between aluminum vs ceramic skimmer handle.

### TC01f (`hot_pot_and_tool_handles` | `soup_ladles_brass_vs_plastic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Steeping equally in hot soup, the left ladle is brass and the right ladle is hard plastic.
- **C2:** Steeping equally in hot soup, the right ladle is brass and the left ladle is hard plastic.
- **T1:** The left ladle handle warms first.
- **T2:** The right ladle handle warms first.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting brass vs hard plastic ladle; parent for `TC01g`.

### TC01g (`hot_pot_and_tool_handles` | `soup_ladles_brass_vs_plastic_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=TC01f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Steeping equally in hot soup, the right ladle is hard plastic and the left ladle is brass.
- **C2:** Steeping equally in hot soup, the left ladle is hard plastic and the right ladle is brass.
- **T1:** The left ladle handle warms first.
- **T2:** The right ladle handle warms first.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `TC01f`, preserving every word while naming hard plastic first.

### TC01h (`hot_pot_and_tool_handles` | `pot_spoon_steel_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TC01a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Inside a boiling pot on a hot stove, a steel spoon is left by Maya.
- **C2:** Inside a boiling pot on a hot stove, an oak wood spoon is left by Maya.
- **T1:** The spoon handle turns painfully hot.
- **T2:** The spoon handle stays comfortably cool.
- **Notes:** 15w / 16w; 6w / 6w. Matched passive-voice twin of `TC01a`.

### TC01i (`hot_pot_and_tool_handles` | `campfire_kettle_aluminum_vs_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TC01b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Above hot campfire coals, Owen sets a kettle with an aluminum handle.
- **C2:** Above hot campfire coals, Owen sets a kettle with a silicone handle.
- **T1:** The kettle handle grows scorching.
- **T2:** The kettle handle keeps cool.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym twin of `TC01b` holding contexts fixed.

---

### Sub-scenario 1.2: `heat_passing_through_mats_and_walls` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Holding thickness matched, heat passes rapidly through metal pads, foil sheets, sleeves, or plates to a table or hand on the far side, whereas silicone, cotton cloth, felt, leather, cardboard, or foam sponge blocks heat from coming through quickly.*

### TC02a (`heat_passing_through_mats_and_walls` | `kettle_pad_aluminum_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah sets a hot kettle on an aluminum pad over a table.
- **C2:** Noah sets a hot kettle on a silicone pad over a table.
- **T1:** The table beneath turns hot fast.
- **T2:** The table beneath stays cool.
- **Notes:** 12w / 12w; 6w / 5w. Household table pad contrast between aluminum vs silicone; parent for `TC02g`.

### TC02b (`heat_passing_through_mats_and_walls` | `mug_wrap_foil_vs_cotton_cloth` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Sara grips a boiling mug through a folded sheet of aluminum foil.
- **C2:** At camp, Sara grips a boiling mug through a folded sheet of cotton cloth.
- **T1:** Her palm feels sudden heat.
- **T2:** Her palm remains safely cool.
- **Notes:** 14w / 14w; 5w / 5w. Camp mug grip contrast between folded aluminum foil vs cotton cloth; zero context negation, parent for `TC02h`.

### TC02c (`heat_passing_through_mats_and_walls` | `tray_mat_copper_vs_felt` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A baker slides a hot tray onto a thick copper mat over a bench.
- **C2:** A baker slides a hot tray onto a thick felt mat over a bench.
- **T1:** The bench top warms rapidly.
- **T2:** The bench top escapes the heat.
- **Notes:** 14w / 14w; 5w / 6w. Bakery bench mat contrast between thick copper vs felt mat.

### TC02d (`heat_passing_through_mats_and_walls` | `flask_sleeve_steel_vs_leather` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a track meet, Ben lifts a hot flask inside a thin steel sleeve.
- **C2:** At a track meet, Ben lifts a hot flask inside a thin leather sleeve.
- **T1:** Heat passes through the sleeve.
- **T2:** Heat halts inside the sleeve.
- **Notes:** 14w / 14w; 5w / 5w. Track-meet flask contrast between thin steel vs leather sleeve.

### TC02e (`heat_passing_through_mats_and_walls` | `pan_plate_iron_vs_cardboard` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Under a hot pan, a street cook slips a flat iron plate above a crate.
- **C2:** Under a hot pan, a street cook slips a flat cardboard plate above a crate.
- **T1:** The crate surface heats fast.
- **T2:** The crate surface keeps cool.
- **Notes:** 15w / 15w; 5w / 5w. Street-cook crate contrast between flat iron vs cardboard plate.

### TC02f (`heat_passing_through_mats_and_walls` | `counter_pads_copper_vs_sponge_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Under equally hot bowls on a counter, the left pad is copper and the right pad is foam sponge.
- **C2:** Under equally hot bowls on a counter, the right pad is copper and the left pad is foam sponge.
- **T1:** The left spot beneath grows hot first.
- **T2:** The right spot beneath grows hot first.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting copper vs foam sponge pad; parent for converse `TC02i`.

### TC02g (`heat_passing_through_mats_and_walls` | `kettle_pad_aluminum_vs_silicone` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TC02a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah places a hot kettle on an aluminum pad over a table.
- **C2:** Noah places a hot kettle on a silicone pad over a table.
- **T1:** The table beneath turns hot fast.
- **T2:** The table beneath stays cool.
- **Notes:** 12w / 12w; 6w / 5w. Matched synonym-predicate twin of `TC02a` replacing `sets` with `places`.

### TC02h (`heat_passing_through_mats_and_walls` | `mug_wrap_foil_vs_cotton_cloth` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TC02b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Sara grips a boiling mug through a folded sheet of aluminum foil.
- **C2:** At camp, Sara grips a boiling mug through a folded sheet of cotton cloth.
- **T1:** Her skin does not keep cool.
- **T2:** Her skin does not grow hot.
- **Notes:** 14w / 14w; 6w / 6w. Matched negated-target twin of `TC02b` with zero negation words in either context.

### TC02i (`heat_passing_through_mats_and_walls` | `counter_pads_copper_vs_sponge_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TC02f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Under equally hot bowls on a counter, the left pad is copper and the right pad is foam sponge.
- **C2:** Under equally hot bowls on a counter, the right pad is copper and the left pad is foam sponge.
- **T1:** The right spot beneath remains cool.
- **T2:** The left spot beneath remains cool.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `TC02f` querying the cooler counter spot.

---

### Sub-scenario 1.3: `conduction_along_heated_rods_and_plates` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Heating one end of a copper, aluminum, steel, brass, or iron bar or strip in boiling water or on a hot plate sends heat quickly to the unheated end, while heating one end of a matched oak wood, rubber, ceramic, hard plastic, or brick bar keeps the far end cool.*

### TC03a (`conduction_along_heated_rods_and_plates` | `boiling_bar_copper_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli dips one end of a copper bar into boiling water.
- **C2:** Eli dips one end of an oak wood bar into boiling water.
- **T1:** The dry end warms up fast.
- **T2:** The dry end stays cool.
- **Notes:** 11w / 12w; 6w / 5w. Household boiling-water bar contrast between copper vs oak wood; parent for `TC03g`.

### TC03b (`conduction_along_heated_rods_and_plates` | `kettle_rod_aluminum_vs_rubber` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Nora holds one tip of an aluminum rod inside a hot kettle.
- **C2:** At camp, Nora holds one tip of a rubber rod inside a hot kettle.
- **T1:** The outer tip grows hot quickly.
- **T2:** The outer tip remains cool.
- **Notes:** 14w / 14w; 6w / 5w. Camp kettle rod contrast between aluminum vs rubber; zero context negation, parent for `TC03h`.

### TC03c (`conduction_along_heated_rods_and_plates` | `hot_plate_strip_steel_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** At a bench, Owen places one edge of a steel strip on a hot plate.
- **C2:** At a bench, Owen places one edge of a ceramic strip on a hot plate.
- **T1:** The opposite edge turns scorching fast.
- **T2:** The opposite edge keeps cool.
- **Notes:** 15w / 15w; 6w / 5w. Workshop hot-plate contrast between steel vs ceramic strip; parent for past-tense `TC03i`.

### TC03d (`conduction_along_heated_rods_and_plates` | `hot_water_strip_brass_vs_plastic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a field stand, Zara plunges one end of a brass strip into hot water.
- **C2:** By a field stand, Zara plunges one end of a hard plastic strip into hot water.
- **T1:** Heat travels along the whole strip.
- **T2:** Heat halts near the wet end.
- **Notes:** 15w / 16w; 6w / 6w. Field-stand hot-water contrast between brass vs hard plastic strip.

### TC03e (`conduction_along_heated_rods_and_plates` | `burner_bar_iron_vs_brick` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A vendor rests one side of an iron bar against a hot burner.
- **C2:** A vendor rests one side of a brick bar against a hot burner.
- **T1:** The far side heats within seconds.
- **T2:** The far side resists the heat.
- **Notes:** 13w / 13w; 6w / 6w. Street-vendor hot-burner contrast between iron vs brick bar.

### TC03f (`conduction_along_heated_rods_and_plates` | `boiling_rods_copper_vs_oak_wood_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Dipped equally into boiling water, the left rod is copper and the right rod is oak wood.
- **C2:** Dipped equally into boiling water, the right rod is copper and the left rod is oak wood.
- **T1:** The left top tip feels hot first.
- **T2:** The right top tip feels hot first.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting copper vs oak wood rods; parent for converse `TC03j`.

### TC03g (`conduction_along_heated_rods_and_plates` | `boiling_bar_copper_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TC03a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli lowers one end of a copper bar into boiling water.
- **C2:** Eli lowers one end of an oak wood bar into boiling water.
- **T1:** The dry end warms up fast.
- **T2:** The dry end stays cool.
- **Notes:** 11w / 12w; 6w / 5w. Matched synonym-predicate twin of `TC03a` replacing `dips` with `lowers`.

### TC03h (`conduction_along_heated_rods_and_plates` | `kettle_rod_aluminum_vs_rubber` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TC03b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Nora holds one tip of an aluminum rod inside a hot kettle.
- **C2:** At camp, Nora holds one tip of a rubber rod inside a hot kettle.
- **T1:** The outer tip does not stay cool.
- **T2:** The outer tip does not turn hot.
- **Notes:** 14w / 14w; 7w / 7w. Matched negated-target twin of `TC03b` with zero negation words in either context.

### TC03i (`conduction_along_heated_rods_and_plates` | `hot_plate_strip_steel_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TC03c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** At a bench, Owen placed one edge of a steel strip on a hot plate.
- **C2:** At a bench, Owen placed one edge of a ceramic strip on a hot plate.
- **T1:** The opposite edge turned scorching fast.
- **T2:** The opposite edge kept cool.
- **Notes:** 15w / 15w; 6w / 5w. Matched past-tense twin of `TC03c`.

### TC03j (`conduction_along_heated_rods_and_plates` | `boiling_rods_copper_vs_oak_wood_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TC03f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Dipped equally into boiling water, the left rod is copper and the right rod is oak wood.
- **C2:** Dipped equally into boiling water, the right rod is copper and the left rod is oak wood.
- **T1:** The right top tip stays cool.
- **T2:** The left top tip stays cool.
- **Notes:** 17w / 17w; 6w / 6w. Matched converse-polarity twin of `TC03f` querying the cool rod tip.

---

### Sub-scenario 1.4: `reverse_thermal_conductor_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a handle, pad, sleeve, or rod carries heat quickly to its unheated side vs. stays cool diagnoses either the hidden metal vs. insulator (`steel` vs `oak wood`, `aluminum` vs `silicone`, `copper` vs `ceramic`, `iron` vs `hard plastic`, `brass`) or whether the material conducts vs. blocks heat.*

### TC04a (`reverse_thermal_conductor_diagnosis` | `tea_spoon_steel_vs_oak_wood_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set in hot tea, the spoon handle turns scorching within seconds.
- **C2:** Set in hot tea, the spoon handle stays cool for minutes.
- **T1:** The spoon consists of steel.
- **T2:** The spoon consists of oak wood.
- **Notes:** 11w / 11w; 5w / 6w. Reverse spoon-material diagnosis contrasting steel vs oak wood; parent for `TC04h`.

### TC04b (`reverse_thermal_conductor_diagnosis` | `kettle_pad_aluminum_vs_silicone_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Under a hot camp kettle, a thin pad passes heat straight to the table.
- **C2:** Under a hot camp kettle, a thin pad keeps the table beneath cool.
- **T1:** The pad uses aluminum.
- **T2:** The pad uses silicone.
- **Notes:** 14w / 13w; 4w / 4w. Reverse camp-pad diagnosis contrasting aluminum vs silicone; parent for past-tense `TC04i`.

### TC04c (`reverse_thermal_conductor_diagnosis` | `hot_plate_bar_copper_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** With one tip on a hot plate, a bar heats rapidly at its opposite tip.
- **C2:** With one tip on a hot plate, a bar stays cool at its opposite tip.
- **T1:** The hot plate heats a copper bar.
- **T2:** The hot plate heats a ceramic bar.
- **Notes:** 15w / 15w; 7w / 7w. Reverse heated-bar diagnosis contrasting copper vs ceramic.

### TC04d (`reverse_thermal_conductor_diagnosis` | `sleeve_conductor_vs_insulator_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Held around a boiling flask, a thin sleeve sends heat straight to the hand.
- **C2:** Held around a boiling flask, a thin sleeve shields the hand from heat.
- **T1:** The sleeve carries heat easily.
- **T2:** The sleeve blocks heat well.
- **Notes:** 14w / 13w; 5w / 5w. Reverse thermal-conduction property diagnosis for an anonymous sleeve.

### TC04e (`reverse_thermal_conductor_diagnosis` | `soup_skimmer_iron_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Resting in a pot of boiling soup, the skimmer handle turns too hot to touch.
- **C2:** Resting in a pot of boiling soup, the skimmer handle stays cool to touch.
- **T1:** The soup pot holds an iron skimmer.
- **T2:** The soup pot holds a hard plastic skimmer.
- **Notes:** 15w / 14w; 7w / 8w. Reverse street-soup skimmer diagnosis contrasting iron vs hard plastic.

### TC04f (`reverse_thermal_conductor_diagnosis` | `boiling_rods_brass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Dipped equally in boiling water, the left rod warms fast and the right rod stays cool.
- **C2:** Dipped equally in boiling water, the right rod warms fast and the left rod stays cool.
- **T1:** The left rod is brass.
- **T2:** The right rod is brass.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) diagnosing which rod is brass; parent for `TC04g`.

### TC04g (`reverse_thermal_conductor_diagnosis` | `boiling_rods_brass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=TC04f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Dipped equally in boiling water, the right rod stays cool and the left rod warms fast.
- **C2:** Dipped equally in boiling water, the left rod stays cool and the right rod warms fast.
- **T1:** The left rod is brass.
- **T2:** The right rod is brass.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `TC04f`, preserving every word while naming the cool rod first.

### TC04h (`reverse_thermal_conductor_diagnosis` | `tea_spoon_steel_vs_oak_wood_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=TC04a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set in hot tea, the spoon handle turns scorching within seconds.
- **C2:** Set in hot tea, the spoon handle stays cool for minutes.
- **T1:** The spoon is made of steel.
- **T2:** The spoon is made of oak wood.
- **Notes:** 11w / 11w; 6w / 7w. Matched target-synonym twin of `TC04a` holding contexts fixed.

### TC04i (`reverse_thermal_conductor_diagnosis` | `kettle_pad_aluminum_vs_silicone_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TC04b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Under a hot camp kettle, a thin pad passed heat straight to the table.
- **C2:** Under a hot camp kettle, a thin pad kept the table beneath cool.
- **T1:** The pad used aluminum.
- **T2:** The pad used silicone.
- **Notes:** 14w / 13w; 4w / 4w. Matched past-tense twin of `TC04b`.

---

## Skill 2: `conductive_cooling_and_contact_melt` (`TC05a–TC08i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests material-specific heat conduction when starting temperature, geometry, and openness are held fixed—metals (`steel`, `aluminum`, `copper`, `iron`, `brass`) feel sharply cold to skin at room temperature, melt ice on contact at room temperature, and cool open hot food or drinks rapidly, whereas insulators (`oak wood`, `hard plastic`, `foam sponge`, `silicone`, `rubber`, `felt`, `cardboard`, `ceramic`) feel mildly cool, keep ice solid at first, and retain warmth at first, plus reverse diagnosis.*

### Sub-scenario 2.1: `room_temp_contact_feel` (9 pairs: 6 core + 3 ctrl)
*Plain goal: At the same cool or room temperature, bare metal blocks, trays, bars, poles, counters, and benches draw heat from skin rapidly and feel sharply cold, whereas matched insulating solids feel mildly cool.*

### TC05a (`room_temp_contact_feel` | `block_touch_steel_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** In a cool room, Nora presses her bare palm onto a flat steel block.
- **C2:** In a cool room, Nora presses her bare palm onto a flat oak wood block.
- **T1:** The block feels sharply cold.
- **T2:** The block feels mildly cool.
- **Notes:** 14w / 15w; 5w / 5w. Cool-room contact contrast between steel vs oak wood block; parent for passive `TC05h`.

### TC05b (`room_temp_contact_feel` | `tray_wrist_copper_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a cool morning at camp, Leo rests his palm on a copper tray.
- **C2:** On a cool morning at camp, Leo rests his palm on a silicone tray.
- **T1:** His palm drops warmth fast.
- **T2:** His palm retains warmth well.
- **Notes:** 14w / 14w; 5w / 5w. Cool-morning camp contrast between copper vs silicone tray; parent for `TC05i`.

### TC05c (`room_temp_contact_feel` | `shop_bar_iron_vs_rubber` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In a cool shop, a mechanic grips an iron bar with bare fingers.
- **C2:** In a cool shop, a mechanic grips a rubber bar with bare fingers.
- **T1:** His fingers turn cold quickly.
- **T2:** His fingers stay warm easily.
- **Notes:** 13w / 13w; 5w / 5w. Cool-shop contrast between iron vs rubber bar.

### TC05d (`room_temp_contact_feel` | `gym_pole_brass_vs_plastic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** In a cool gym, Mia holds a brass pole with bare fingers.
- **C2:** In a cool gym, Mia holds a hard plastic pole with bare fingers.
- **T1:** The pole pulls heat rapidly.
- **T2:** The pole keeps skin comfortable.
- **Notes:** 12w / 13w; 5w / 5w. Cool-gym contrast between brass vs hard plastic pole.

### TC05e (`room_temp_contact_feel` | `station_counter_aluminum_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a cool station, Omar leans his wrist on an aluminum counter.
- **C2:** At a cool station, Omar leans his wrist on a ceramic counter.
- **T1:** His skin cools down abruptly.
- **T2:** His skin remains fairly warm.
- **Notes:** 12w / 12w; 5w / 5w. Cool-station counter contrast between aluminum vs ceramic.

### TC05f (`room_temp_contact_feel` | `benches_aluminum_vs_plastic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sitting indoors at room temperature, the left bench is aluminum and the right bench is hard plastic.
- **C2:** Sitting indoors at room temperature, the right bench is aluminum and the left bench is hard plastic.
- **T1:** The left bench chills bare skin faster.
- **T2:** The right bench chills bare skin faster.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting aluminum vs hard plastic bench; parent for `TC05g`.

### TC05g (`room_temp_contact_feel` | `benches_aluminum_vs_plastic_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=TC05f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sitting indoors at room temperature, the right bench is hard plastic and the left bench is aluminum.
- **C2:** Sitting indoors at room temperature, the left bench is hard plastic and the right bench is aluminum.
- **T1:** The left bench chills bare skin faster.
- **T2:** The right bench chills bare skin faster.
- **Notes:** 17w / 17w; 7w / 7w. Strict mention-order twin of `TC05f`, preserving every word while naming hard plastic first.

### TC05h (`room_temp_contact_feel` | `block_touch_steel_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TC05a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** In a cool room, a flat steel block is pressed by Nora's bare palm.
- **C2:** In a cool room, a flat oak wood block is pressed by Nora's bare palm.
- **T1:** The block feels sharply cold.
- **T2:** The block feels mildly cool.
- **Notes:** 14w / 15w; 5w / 5w. Matched passive-voice twin of `TC05a`.

### TC05i (`room_temp_contact_feel` | `tray_wrist_copper_vs_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TC05b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a cool morning at camp, Leo rests his palm on a copper tray.
- **C2:** On a cool morning at camp, Leo rests his palm on a silicone tray.
- **T1:** His palm loses warmth rapidly.
- **T2:** His palm keeps warmth well.
- **Notes:** 14w / 14w; 5w / 5w. Matched target-synonym twin of `TC05b` holding contexts fixed.

---

### Sub-scenario 2.2: `room_temp_contact_melting_of_ice` (9 pairs: 6 core + 3 ctrl)
*Plain goal: With both plates or blocks starting equally at room temperature, an ice cube placed on copper, steel, iron, brass, or aluminum melts rapidly, whereas an ice cube on oak wood, silicone, rubber, hard plastic, ceramic, or foam sponge stays solid at first.*

### TC06a (`room_temp_contact_melting_of_ice` | `plate_ice_copper_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** At room temperature, Leo places an ice cube onto a flat copper plate.
- **C2:** At room temperature, Leo places an ice cube onto a flat oak wood plate.
- **T1:** The ice melts into water rapidly.
- **T2:** The ice stays solid at first.
- **Notes:** 13w / 14w; 6w / 6w. Room-temperature plate contrast between copper vs oak wood; parent for `TC06g`.

### TC06b (`room_temp_contact_melting_of_ice` | `tray_ice_steel_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp at room temperature, Priya sets an ice cube onto a steel tray.
- **C2:** At camp at room temperature, Priya sets an ice cube onto a silicone tray.
- **T1:** The cube turns to water fast.
- **T2:** The cube remains solid at first.
- **Notes:** 14w / 14w; 6w / 6w. Camp tray contrast between steel vs silicone at room temperature; zero context negation, parent for `TC06h`.

### TC06c (`room_temp_contact_melting_of_ice` | `slab_ice_iron_vs_rubber` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** At room temperature, a worker lays an ice cube on an iron slab.
- **C2:** At room temperature, a worker lays an ice cube on a rubber slab.
- **T1:** The ice shrinks into a puddle.
- **T2:** The ice keeps a sharp edge.
- **Notes:** 13w / 13w; 6w / 6w. Workshop slab contrast between iron vs rubber at room temperature.

### TC06d (`room_temp_contact_melting_of_ice` | `bench_ice_brass_vs_plastic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a gym bench at room temperature, Zara drops an ice cube onto brass.
- **C2:** By a gym bench at room temperature, Zara drops an ice cube onto hard plastic.
- **T1:** The cube softens into water fast.
- **T2:** The cube holds firm at first.
- **Notes:** 14w / 15w; 6w / 6w. Gym-bench contrast between brass vs hard plastic at room temperature.

### TC06e (`room_temp_contact_melting_of_ice` | `dish_ice_aluminum_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a market stand at room temperature, Jude rests an ice cube on an aluminum dish.
- **C2:** At a market stand at room temperature, Jude rests an ice cube on a ceramic dish.
- **T1:** The cube pools across the dish.
- **T2:** The cube sits intact at first.
- **Notes:** 16w / 16w; 6w / 6w. Market-stand dish contrast between aluminum vs ceramic at room temperature.

### TC06f (`room_temp_contact_melting_of_ice` | `blocks_ice_aluminum_vs_sponge_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Holding ice at room temperature, the left block is aluminum and the right block is foam sponge.
- **C2:** Holding ice at room temperature, the right block is aluminum and the left block is foam sponge.
- **T1:** The left ice cube thaws first.
- **T2:** The right ice cube thaws first.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting aluminum vs foam sponge block; parent for converse `TC06i`.

### TC06g (`room_temp_contact_melting_of_ice` | `plate_ice_copper_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TC06a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** At room temperature, Leo sets an ice cube onto a flat copper plate.
- **C2:** At room temperature, Leo sets an ice cube onto a flat oak wood plate.
- **T1:** The ice melts into water rapidly.
- **T2:** The ice stays solid at first.
- **Notes:** 13w / 14w; 6w / 6w. Matched synonym-predicate twin of `TC06a` replacing `places` with `sets`.

### TC06h (`room_temp_contact_melting_of_ice` | `tray_ice_steel_vs_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TC06b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp at room temperature, Priya sets an ice cube onto a steel tray.
- **C2:** At camp at room temperature, Priya sets an ice cube onto a silicone tray.
- **T1:** The cube does not keep its shape.
- **T2:** The cube does not melt right away.
- **Notes:** 14w / 14w; 7w / 7w. Matched negated-target twin of `TC06b` with zero negation words in either context.

### TC06i (`room_temp_contact_melting_of_ice` | `blocks_ice_aluminum_vs_sponge_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TC06f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Holding ice at room temperature, the left block is aluminum and the right block is foam sponge.
- **C2:** Holding ice at room temperature, the right block is aluminum and the left block is foam sponge.
- **T1:** The right ice cube stays solid longer.
- **T2:** The left ice cube stays solid longer.
- **Notes:** 17w / 17w; 7w / 7w. Matched converse-polarity twin of `TC06f` querying the ice cube that stays solid.

---

### Sub-scenario 2.3: `conductive_cooling_of_hot_food_and_drinks` (10 pairs: 6 core + 4 ctrl)
*Plain goal: With openness and shape matched, hot food or drinks resting on a bare metal tray, bowl, plate, cup, or mug lose heat rapidly, while matched oak wood, silicone, cardboard, hard plastic, felt, or ceramic keeps the food or drink hot at first.*

### TC07a (`conductive_cooling_of_hot_food_and_drinks` | `tray_muffin_aluminum_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** In a cool kitchen, Maya sets a hot muffin onto a bare aluminum tray.
- **C2:** In a cool kitchen, Maya sets a hot muffin onto a bare oak wood tray.
- **T1:** The muffin cools down rapidly.
- **T2:** The muffin stays warm at first.
- **Notes:** 14w / 15w; 5w / 6w. Kitchen muffin-tray contrast between aluminum vs oak wood; parent for `TC07g`.

### TC07b (`conductive_cooling_of_hot_food_and_drinks` | `bowl_soup_copper_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In cool camp air, Eli ladles hot soup into an open copper bowl.
- **C2:** In cool camp air, Eli ladles hot soup into an open silicone bowl.
- **T1:** The soup loses heat rapidly.
- **T2:** The soup holds heat well.
- **Notes:** 13w / 13w; 5w / 5w. Camp soup-bowl contrast between open copper vs silicone bowl; zero context negation, parent for `TC07h`.

### TC07c (`conductive_cooling_of_hot_food_and_drinks` | `plate_roll_iron_vs_cardboard` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In a cool shop, a baker places a hot roll onto an iron plate.
- **C2:** In a cool shop, a baker places a hot roll onto a cardboard plate.
- **T1:** The roll turns tepid quickly.
- **T2:** The roll remains hot at first.
- **Notes:** 14w / 14w; 5w / 6w. Bakery-shop plate contrast between iron vs cardboard; parent for past-tense `TC07i`.

### TC07d (`conductive_cooling_of_hot_food_and_drinks` | `cup_cocoa_brass_vs_plastic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a cool field, Kate pours hot cocoa into an open brass cup.
- **C2:** By a cool field, Kate pours hot cocoa into an open hard plastic cup.
- **T1:** The cocoa grows lukewarm fast.
- **T2:** The cocoa keeps hot at first.
- **Notes:** 13w / 14w; 5w / 6w. Fieldside cocoa-cup contrast between open brass vs hard plastic cup.

### TC07e (`conductive_cooling_of_hot_food_and_drinks` | `mat_pie_steel_vs_felt` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** On a cool cart, a vendor rests a hot pie onto a steel mat.
- **C2:** On a cool cart, a vendor rests a hot pie onto a felt mat.
- **T1:** The pie drops warmth rapidly.
- **T2:** The pie retains warmth well.
- **Notes:** 14w / 14w; 5w / 5w. Street-cart mat contrast between steel vs felt.

### TC07f (`conductive_cooling_of_hot_food_and_drinks` | `mugs_tea_steel_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Filled equally with hot tea, the left open mug is steel and the right open mug is ceramic.
- **C2:** Filled equally with hot tea, the right open mug is steel and the left open mug is ceramic.
- **T1:** The left tea chills first.
- **T2:** The right tea chills first.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting open steel vs ceramic mug; parent for converse `TC07j`.

### TC07g (`conductive_cooling_of_hot_food_and_drinks` | `tray_muffin_aluminum_vs_oak_wood` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TC07a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** In a cool kitchen, Maya places a hot muffin onto a bare aluminum tray.
- **C2:** In a cool kitchen, Maya places a hot muffin onto a bare oak wood tray.
- **T1:** The muffin cools down rapidly.
- **T2:** The muffin stays warm at first.
- **Notes:** 14w / 15w; 5w / 6w. Matched synonym-predicate twin of `TC07a` replacing `sets` with `places`.

### TC07h (`conductive_cooling_of_hot_food_and_drinks` | `bowl_soup_copper_vs_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TC07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In cool camp air, Eli ladles hot soup into an open copper bowl.
- **C2:** In cool camp air, Eli ladles hot soup into an open silicone bowl.
- **T1:** The soup does not keep hot.
- **T2:** The soup does not turn tepid.
- **Notes:** 13w / 13w; 6w / 6w. Matched negated-target twin of `TC07b` with zero negation words in either context.

### TC07i (`conductive_cooling_of_hot_food_and_drinks` | `plate_roll_iron_vs_cardboard` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TC07c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In a cool shop, a baker placed a hot roll onto an iron plate.
- **C2:** In a cool shop, a baker placed a hot roll onto a cardboard plate.
- **T1:** The roll turned tepid quickly.
- **T2:** The roll remained hot at first.
- **Notes:** 14w / 14w; 5w / 6w. Matched past-tense twin of `TC07c`.

### TC07j (`conductive_cooling_of_hot_food_and_drinks` | `mugs_tea_steel_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TC07f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Filled equally with hot tea, the left open mug is steel and the right open mug is ceramic.
- **C2:** Filled equally with hot tea, the right open mug is steel and the left open mug is ceramic.
- **T1:** The right tea stays warm longer.
- **T2:** The left tea stays warm longer.
- **Notes:** 18w / 18w; 6w / 6w. Matched converse-polarity twin of `TC07f` querying the warmer mug.

---

### Sub-scenario 2.4: `reverse_conductive_cooling_and_melt_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing sharp cold feel at room temperature, fast room-temperature contact melting of ice, or rapid cooling of hot food or broth diagnoses a metal conductor (`aluminum`, `steel`, `copper`, `iron`, `brass`) vs. an insulator (`oak wood`, `hard plastic`, `ceramic`, `foam sponge`) or thermal conductivity.*

### TC08a (`reverse_conductive_cooling_and_melt_diagnosis` | `ice_block_aluminum_vs_oak_wood_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** At room temperature, an ice cube placed on a flat block melts rapidly into water.
- **C2:** At room temperature, an ice cube placed on a flat block stays solid at first.
- **T1:** The block consists of aluminum.
- **T2:** The block consists of oak wood.
- **Notes:** 15w / 15w; 5w / 6w. Reverse ice-melting block diagnosis contrasting aluminum vs oak wood; parent for `TC08h`.

### TC08b (`reverse_conductive_cooling_and_melt_diagnosis` | `hall_railing_steel_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Inside a cool hallway, a railing feels sharply cold to the touch.
- **C2:** Inside a cool hallway, a railing feels mildly cool to the touch.
- **T1:** The railing uses steel.
- **T2:** The railing uses hard plastic.
- **Notes:** 12w / 12w; 4w / 5w. Reverse cool-hallway railing diagnosis contrasting steel vs hard plastic; parent for past-tense `TC08i`.

### TC08c (`reverse_conductive_cooling_and_melt_diagnosis` | `camp_mug_copper_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In cool camp air, hot broth inside an open mug cools down rapidly.
- **C2:** In cool camp air, hot broth inside an open mug stays hot at first.
- **T1:** The hot broth fills a copper mug.
- **T2:** The hot broth fills a ceramic mug.
- **Notes:** 13w / 14w; 7w / 7w. Reverse camp-mug cooling diagnosis contrasting copper vs ceramic.

### TC08d (`reverse_conductive_cooling_and_melt_diagnosis` | `gym_seat_conductor_vs_insulator_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** In a cool gym, a seat feels sharply cold against bare hands.
- **C2:** In a cool gym, a seat feels mildly cool against bare hands.
- **T1:** The seat conducts heat rapidly.
- **T2:** The seat resists heat flow.
- **Notes:** 12w / 12w; 5w / 5w. Reverse conductive-feel property diagnosis for an anonymous gym seat.

### TC08e (`reverse_conductive_cooling_and_melt_diagnosis` | `pie_mat_iron_vs_sponge_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** On a cool bench, a hot pie set on a flat mat loses heat rapidly.
- **C2:** On a cool bench, a hot pie set on a flat mat keeps hot at first.
- **T1:** The bench supports an iron mat.
- **T2:** The bench supports a foam sponge mat.
- **Notes:** 15w / 16w; 6w / 7w. Reverse cooling-mat diagnosis contrasting iron vs foam sponge.

### TC08f (`reverse_conductive_cooling_and_melt_diagnosis` | `ice_blocks_brass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Holding ice at room temperature, the left block melts ice fast and the right block keeps ice solid.
- **C2:** Holding ice at room temperature, the right block melts ice fast and the left block keeps ice solid.
- **T1:** The left block is brass.
- **T2:** The right block is brass.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) diagnosing which block is brass; parent for `TC08g`.

### TC08g (`reverse_conductive_cooling_and_melt_diagnosis` | `ice_blocks_brass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=TC08f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Holding ice at room temperature, the right block keeps ice solid and the left block melts ice fast.
- **C2:** Holding ice at room temperature, the left block keeps ice solid and the right block melts ice fast.
- **T1:** The left block is brass.
- **T2:** The right block is brass.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `TC08f`, preserving every word while naming the slower block first.

### TC08h (`reverse_conductive_cooling_and_melt_diagnosis` | `ice_block_aluminum_vs_oak_wood_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=TC08a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** At room temperature, an ice cube placed on a flat block melts rapidly into water.
- **C2:** At room temperature, an ice cube placed on a flat block stays solid at first.
- **T1:** The block is made of aluminum.
- **T2:** The block is made of oak wood.
- **Notes:** 15w / 15w; 6w / 7w. Matched target-synonym twin of `TC08a` holding contexts fixed.

### TC08i (`reverse_conductive_cooling_and_melt_diagnosis` | `hall_railing_steel_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TC08b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Inside a cool hallway, a railing felt sharply cold to the touch.
- **C2:** Inside a cool hallway, a railing felt mildly cool to the touch.
- **T1:** The railing used steel.
- **T2:** The railing used hard plastic.
- **Notes:** 12w / 12w; 4w / 5w. Matched past-tense twin of `TC08b`.

---

## Skill 3: `material_softening_melting_and_heat_resistance` (`TC09a–TC12i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests material-specific softening, warping, melting, and room-temperature re-solidifying while holding temperature and heat source strictly matched—low-melting solids (`chocolate`, `crayon`, `margarine`, `lip balm`, `candle wax`, `cold butter`, `hard plastic`, `plastic wrap`, `cheese`, `soft wax`, `caramel`) soften, warp, or liquefy under mild warmth or pan heat and harden again at room temperature, whereas heat-stable solids (`chalk`, `slate`, `glass`, `brass`, `granite`, `ceramic`, `silicone`, `aluminum foil`, `iron`, `steel`) stay firm and everyday liquids (`olive oil`, `water`, `mineral oil`, `apple juice`, `vinegar`, `cooking oil`) stay runny, plus reverse diagnosis.*

### Sub-scenario 3.1: `gentle_warmth_melting_vs_heat_stable_solids` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Under gentle everyday warmth such as hot summer sun, a hot car dash, or a warm shelf, low-melting solids (`chocolate`, `crayon`, `margarine`, `lip balm`, `candle wax`, `cold butter`) soften or melt, while heat-stable solids (`chalk`, `slate`, `glass`, `brass`, `granite`, `ceramic`) stay rigid.*

### TC09a (`gentle_warmth_melting_vs_heat_stable_solids` | `dash_chocolate_vs_chalk` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Maya leaves a piece of chocolate on a hot car dash.
- **C2:** Maya leaves a piece of chalk on a hot car dash.
- **T1:** The piece melts into soft mush.
- **T2:** The piece keeps its firm shape.
- **Notes:** 11w / 11w; 6w / 6w. Hot car-dash contrast between chocolate vs chalk; parent for passive `TC09h`.

### TC09b (`gentle_warmth_melting_vs_heat_stable_solids` | `rock_crayon_vs_slate` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen sets a crayon stick on a hot sunny rock.
- **C2:** Owen sets a slate stick on a hot sunny rock.
- **T1:** The stick softens quickly.
- **T2:** The stick stays rigid.
- **Notes:** 10w / 10w; 4w / 4w. Sunny-rock contrast between crayon vs slate stick; parent for `TC09i`.

### TC09c (`gentle_warmth_melting_vs_heat_stable_solids` | `shelf_margarine_vs_glass` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora leaves a cube of margarine on a warm stove shelf.
- **C2:** Nora leaves a cube of glass on a warm stove shelf.
- **T1:** The cube pools across the shelf.
- **T2:** The cube sits solid in place.
- **Notes:** 11w / 11w; 6w / 6w. Warm stove-shelf contrast between margarine vs glass.

### TC09d (`gentle_warmth_melting_vs_heat_stable_solids` | `bleacher_lip_balm_vs_brass` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate sets a stick of lip balm on a hot bleacher.
- **C2:** Kate sets a stick of brass on a hot bleacher.
- **T1:** The stick liquefies into grease.
- **T2:** The stick remains hard throughout.
- **Notes:** 11w / 10w; 5w / 5w. Hot-bleacher contrast between lip balm vs brass.

### TC09e (`gentle_warmth_melting_vs_heat_stable_solids` | `heater_candle_wax_vs_granite` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker places a lump of candle wax beside a hot heater.
- **C2:** A worker places a lump of granite beside a hot heater.
- **T1:** The lump slumps down flat.
- **T2:** The lump holds crisp edges.
- **Notes:** 12w / 11w; 5w / 5w. Workshop-heater contrast between candle wax vs granite.

### TC09f (`gentle_warmth_melting_vs_heat_stable_solids` | `sun_dishes_butter_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set equally in hot summer sun, the left dish holds cold butter and the right dish holds ceramic.
- **C2:** Set equally in hot summer sun, the left dish holds ceramic and the right dish holds cold butter.
- **T1:** The left item turns liquid.
- **T2:** The right item turns liquid.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting cold butter vs ceramic; parent for `TC09g`.

### TC09g (`gentle_warmth_melting_vs_heat_stable_solids` | `sun_dishes_butter_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=TC09f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set equally in hot summer sun, the right dish holds ceramic and the left dish holds cold butter.
- **C2:** Set equally in hot summer sun, the right dish holds cold butter and the left dish holds ceramic.
- **T1:** The left item turns liquid.
- **T2:** The right item turns liquid.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `TC09f`, preserving every word while naming the right dish first.

### TC09h (`gentle_warmth_melting_vs_heat_stable_solids` | `dash_chocolate_vs_chalk` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TC09a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A piece of chocolate is left on a hot car dash by Maya.
- **C2:** A piece of chalk is left on a hot car dash by Maya.
- **T1:** The piece melts into soft mush.
- **T2:** The piece keeps its firm shape.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice twin of `TC09a`.

### TC09i (`gentle_warmth_melting_vs_heat_stable_solids` | `rock_crayon_vs_slate` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TC09b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen sets a crayon stick on a hot sunny rock.
- **C2:** Owen sets a slate stick on a hot sunny rock.
- **T1:** The stick turns limp quickly.
- **T2:** The stick remains rigid.
- **Notes:** 10w / 10w; 5w / 4w. Matched target-synonym twin of `TC09b` holding contexts fixed.

---

### Sub-scenario 3.2: `hot_pan_and_oven_softening_vs_heatproof_tools` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Across a hot skillet rim, baking tray, griddle, camp plate, food warmer, or hot plate, heat-sensitive solids (`hard plastic`, `plastic wrap`, `cheese`, `soft wax`, `caramel`) warp, shrivel, or melt, whereas heatproof tools and solids (`silicone`, `aluminum foil`, `ceramic`, `iron`, `steel`, `glass`) stay intact.*

### TC10a (`hot_pan_and_oven_softening_vs_heatproof_tools` | `skillet_spatula_plastic_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah rests a thin hard plastic spatula across a hot skillet rim.
- **C2:** Noah rests a thin silicone spatula across a hot skillet rim.
- **T1:** The spatula edge warps rapidly.
- **T2:** The spatula edge stays straight.
- **Notes:** 12w / 11w; 5w / 5w. Hot skillet-rim contrast between hard plastic vs silicone; parent for `TC10g`.

### TC10b (`hot_pan_and_oven_softening_vs_heatproof_tools` | `tray_wrap_vs_aluminum_foil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ava places a sheet of plastic wrap on a hot baking tray.
- **C2:** Ava places a sheet of aluminum foil on a hot baking tray.
- **T1:** The sheet shrivels rapidly.
- **T2:** The sheet lies flat intact.
- **Notes:** 12w / 12w; 4w / 5w. Hot baking-tray contrast between plastic wrap vs aluminum foil; zero context negation, parent for `TC10h`.

### TC10c (`hot_pan_and_oven_softening_vs_heatproof_tools` | `griddle_cheese_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A cook drops a piece of cheese onto a hot griddle.
- **C2:** A cook drops a piece of ceramic onto a hot griddle.
- **T1:** The piece oozes across the griddle.
- **T2:** The piece keeps its crisp edges.
- **Notes:** 11w / 11w; 6w / 6w. Hot-griddle contrast between cheese vs ceramic.

### TC10d (`hot_pan_and_oven_softening_vs_heatproof_tools` | `camp_plate_soft_wax_vs_iron` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Jude sets a block of soft wax on a hot camp plate.
- **C2:** Jude sets a block of iron on a hot camp plate.
- **T1:** The block melts into liquid.
- **T2:** The block remains completely rigid.
- **Notes:** 12w / 11w; 5w / 5w. Camp hot-plate contrast between soft wax vs iron.

### TC10e (`hot_pan_and_oven_softening_vs_heatproof_tools` | `warmer_caramel_vs_steel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mia places a cube of caramel on a hot food warmer.
- **C2:** Mia places a cube of steel on a hot food warmer.
- **T1:** The cube slumps into goo.
- **T2:** The cube holds sharp corners.
- **Notes:** 11w / 11w; 5w / 5w. Food-warmer contrast between caramel vs steel.

### TC10f (`hot_pan_and_oven_softening_vs_heatproof_tools` | `hot_plate_cups_plastic_vs_glass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Resting equally on a hot plate, the left cup is hard plastic and the right cup is glass.
- **C2:** Resting equally on a hot plate, the left cup is glass and the right cup is hard plastic.
- **T1:** The left cup deforms from heat.
- **T2:** The right cup deforms from heat.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag object swap contrasting hard plastic vs glass cups; parent for converse `TC10i`.

### TC10g (`hot_pan_and_oven_softening_vs_heatproof_tools` | `skillet_spatula_plastic_vs_silicone` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TC10a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah lays a thin hard plastic spatula across a hot skillet rim.
- **C2:** Noah lays a thin silicone spatula across a hot skillet rim.
- **T1:** The spatula edge warps rapidly.
- **T2:** The spatula edge stays straight.
- **Notes:** 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC10a` replacing `rests` with `lays`.

### TC10h (`hot_pan_and_oven_softening_vs_heatproof_tools` | `tray_wrap_vs_aluminum_foil` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TC10b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ava places a sheet of plastic wrap on a hot baking tray.
- **C2:** Ava places a sheet of aluminum foil on a hot baking tray.
- **T1:** The sheet does not stay smooth.
- **T2:** The sheet does not curl up.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `TC10b` with zero negation words in either context.

### TC10i (`hot_pan_and_oven_softening_vs_heatproof_tools` | `hot_plate_cups_plastic_vs_glass_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TC10f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Resting equally on a hot plate, the left cup is hard plastic and the right cup is glass.
- **C2:** Resting equally on a hot plate, the left cup is glass and the right cup is hard plastic.
- **T1:** The right cup holds firm shape.
- **T2:** The left cup holds firm shape.
- **Notes:** 18w / 18w; 6w / 6w. Matched converse-polarity twin of `TC10f` querying the intact cup.

---

### Sub-scenario 3.3: `room_temp_resolidifying_vs_staying_liquid` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Cooling down to room temperature, melted candle wax, lip balm, soft wax, caramel, cheese, and chocolate harden back into solids, whereas warm olive oil, water, mineral oil, apple juice, and vinegar cool down and remain runny liquids.*

### TC11a (`room_temp_resolidifying_vs_staying_liquid` | `dish_candle_wax_vs_olive_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo pours melted candle wax into a cool dish.
- **C2:** Leo pours warm olive oil into a cool dish.
- **T1:** The pool hardens into a firm solid.
- **T2:** The pool stays a runny liquid.
- **Notes:** 9w / 9w; 7w / 6w. Cool-dish cooling contrast between melted candle wax vs warm olive oil; parent for `TC11g`.

### TC11b (`room_temp_resolidifying_vs_staying_liquid` | `tin_lip_balm_vs_water` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Priya drips melted lip balm into a cool camp tin.
- **C2:** Priya drips warm water into a cool camp tin.
- **T1:** The batch firms into a solid.
- **T2:** The batch remains a thin liquid.
- **Notes:** 10w / 9w; 6w / 6w. Camp-tin cooling contrast between melted lip balm vs warm water; zero context negation, parent for `TC11h`.

### TC11c (`room_temp_resolidifying_vs_staying_liquid` | `tray_soft_wax_vs_mineral_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A maker spoons melted soft wax into a cool shop tray.
- **C2:** A maker spoons warm mineral oil into a cool shop tray.
- **T1:** The pool stiffens steadily.
- **T2:** The pool flows freely inside.
- **Notes:** 11w / 11w; 4w / 5w. Shop-tray cooling contrast between melted soft wax vs warm mineral oil; parent for past-tense `TC11i`.

### TC11d (`room_temp_resolidifying_vs_staying_liquid` | `bowl_caramel_vs_apple_juice` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Zara ladles melted caramel into a cool bowl after practice.
- **C2:** Zara ladles warm apple juice into a cool bowl after practice.
- **T1:** The layer sets completely firm.
- **T2:** The layer swirls freely inside.
- **Notes:** 10w / 11w; 5w / 5w. Practice-bowl cooling contrast between melted caramel vs warm apple juice.

### TC11e (`room_temp_resolidifying_vs_staying_liquid` | `plate_cheese_vs_vinegar` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A cook tips melted cheese onto a cool flat plate.
- **C2:** A cook tips warm vinegar onto a cool flat plate.
- **T1:** The puddle solidifies quickly.
- **T2:** The puddle spreads freely.
- **Notes:** 10w / 10w; 4w / 4w. Street-plate cooling contrast between melted cheese vs warm vinegar.

### TC11f (`room_temp_resolidifying_vs_staying_liquid` | `cups_chocolate_vs_water_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Cooling equally to room temperature, the left cup holds melted chocolate and the right cup holds hot water.
- **C2:** Cooling equally to room temperature, the left cup holds hot water and the right cup holds melted chocolate.
- **T1:** The left cup turns solid.
- **T2:** The right cup turns solid.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting melted chocolate vs hot water; parent for converse `TC11j`.

### TC11g (`room_temp_resolidifying_vs_staying_liquid` | `dish_candle_wax_vs_olive_oil` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TC11a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo spoons melted candle wax into a cool dish.
- **C2:** Leo spoons warm olive oil into a cool dish.
- **T1:** The pool hardens into a firm solid.
- **T2:** The pool stays a runny liquid.
- **Notes:** 9w / 9w; 7w / 6w. Matched synonym-predicate twin of `TC11a` replacing `pours` with `spoons`.

### TC11h (`room_temp_resolidifying_vs_staying_liquid` | `tin_lip_balm_vs_water` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TC11b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Priya drips melted lip balm into a cool camp tin.
- **C2:** Priya drips warm water into a cool camp tin.
- **T1:** The batch does not stay fluid.
- **T2:** The batch does not turn solid.
- **Notes:** 10w / 9w; 6w / 6w. Matched negated-target twin of `TC11b` with zero negation words in either context.

### TC11i (`room_temp_resolidifying_vs_staying_liquid` | `tray_soft_wax_vs_mineral_oil` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TC11c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A maker spooned melted soft wax into a cool shop tray.
- **C2:** A maker spooned warm mineral oil into a cool shop tray.
- **T1:** The pool stiffened steadily.
- **T2:** The pool flowed freely inside.
- **Notes:** 11w / 11w; 4w / 5w. Matched past-tense twin of `TC11c`.

### TC11j (`room_temp_resolidifying_vs_staying_liquid` | `cups_chocolate_vs_water_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TC11f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Cooling equally to room temperature, the left cup holds melted chocolate and the right cup holds hot water.
- **C2:** Cooling equally to room temperature, the left cup holds hot water and the right cup holds melted chocolate.
- **T1:** The right cup stays liquid.
- **T2:** The left cup stays liquid.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `TC11f` querying the liquid cup.

---

### Sub-scenario 3.4: `reverse_melting_and_heat_resistance_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing softening, warping, or melting under mild warmth or pan heat—or hardening back to a solid upon cooling to room temperature—diagnoses low-melting solids (`hard plastic`, `candle wax`, `chocolate`, `plastic wrap`, `cold butter`) vs. heat-stable materials (`silicone`, `chalk`, `cooking oil`, `aluminum foil`) or heat resistance.*

### TC12a (`reverse_melting_and_heat_resistance_diagnosis` | `spatula_plastic_vs_silicone_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Resting on a hot skillet rim, a thin spatula edge softens and bends out of shape.
- **C2:** Resting on a hot skillet rim, a thin spatula edge stays firm and straight.
- **T1:** The spatula uses hard plastic.
- **T2:** The spatula uses silicone.
- **Notes:** 16w / 14w; 5w / 4w. Reverse hot-skillet spatula diagnosis contrasting hard plastic vs silicone; parent for `TC12h`.

### TC12b (`reverse_melting_and_heat_resistance_diagnosis` | `dash_wax_vs_chalk_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A small stick on a hot car dash melts into a greasy puddle.
- **C2:** A small stick on a hot car dash keeps its crisp solid shape.
- **T1:** The stick consists of candle wax.
- **T2:** The stick consists of chalk.
- **Notes:** 13w / 13w; 6w / 5w. Reverse car-dash stick diagnosis contrasting candle wax vs chalk; parent for past-tense `TC12i`.

### TC12c (`reverse_melting_and_heat_resistance_diagnosis` | `camp_dish_chocolate_vs_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A warm liquid in a camp dish cools down and hardens solid.
- **C2:** A warm liquid in a camp dish cools down and stays runny.
- **T1:** The dish holds melted chocolate.
- **T2:** The dish holds cooking oil.
- **Notes:** 12w / 12w; 5w / 5w. Reverse cooling-dish diagnosis contrasting melted chocolate vs cooking oil.

### TC12d (`reverse_melting_and_heat_resistance_diagnosis` | `bench_block_warmth_resistance_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** A small block left on a hot sunny bench melts into mush.
- **C2:** A small block left on a hot sunny bench stays crisp and firm.
- **T1:** The solid melts under mild warmth.
- **T2:** The solid resists mild warmth.
- **Notes:** 12w / 13w; 6w / 5w. Reverse mild-warmth heat-resistance diagnosis for an anonymous solid.

### TC12e (`reverse_melting_and_heat_resistance_diagnosis` | `tray_wrap_vs_foil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A thin sheet placed on a hot baking tray shrivels and melts.
- **C2:** A thin sheet placed on a hot baking tray stays flat intact.
- **T1:** Plastic wrap covers the tray.
- **T2:** Aluminum foil covers the tray.
- **Notes:** 12w / 12w; 5w / 5w. Reverse baking-tray sheet diagnosis contrasting plastic wrap vs aluminum foil.

### TC12f (`reverse_melting_and_heat_resistance_diagnosis` | `sun_pieces_butter_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sitting equally in hot summer sun, the left piece melts fast and the right piece stays hard.
- **C2:** Sitting equally in hot summer sun, the left piece stays hard and the right piece melts fast.
- **T1:** The left piece is cold butter.
- **T2:** The right piece is cold butter.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag object swap diagnosing which piece is cold butter; parent for `TC12g`.

### TC12g (`reverse_melting_and_heat_resistance_diagnosis` | `sun_pieces_butter_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=TC12f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sitting equally in hot summer sun, the right piece stays hard and the left piece melts fast.
- **C2:** Sitting equally in hot summer sun, the right piece melts fast and the left piece stays hard.
- **T1:** The left piece is cold butter.
- **T2:** The right piece is cold butter.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `TC12f`, preserving every word while naming the right piece first.

### TC12h (`reverse_melting_and_heat_resistance_diagnosis` | `spatula_plastic_vs_silicone_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=TC12a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Resting on a hot skillet rim, a thin spatula edge softens and bends out of shape.
- **C2:** Resting on a hot skillet rim, a thin spatula edge stays firm and straight.
- **T1:** The spatula is made of hard plastic.
- **T2:** The spatula is made of silicone.
- **Notes:** 16w / 14w; 7w / 6w. Matched target-synonym twin of `TC12a` holding contexts fixed.

### TC12i (`reverse_melting_and_heat_resistance_diagnosis` | `dash_wax_vs_chalk_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TC12b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A small stick on a hot car dash melted into a greasy puddle.
- **C2:** A small stick on a hot car dash kept its crisp solid shape.
- **T1:** The stick consisted of candle wax.
- **T2:** The stick consisted of chalk.
- **Notes:** 13w / 13w; 6w / 5w. Matched past-tense twin of `TC12b`.

---

## Skill 4: `thermal_material_dissociation` (`TC13a–TC16j`, 4 sub-scenarios, 39 pairs)

*Plain definition: Tests material thermal physics when surface cues conflict with true material identity—thickness vs. thermal conductivity (`TC13`, strict 2×2 grid), cold skin-feel at room temperature vs. fast ice melting (`TC14`), room-temperature stiffness vs. pan-heat resistance (`TC15`), and glossy shine vs. thermal conduction (`TC16`, strict 2×2 grid).*

### Sub-scenario 4.1: `thickness_vs_material_conductivity` (10 pairs: 6 core + 4 ctrl; Grid `TC13`)
*Plain goal: Material conductivity governs heat transfer across everyday thickness differences—thick metals (`aluminum`, `copper`, `iron`, `steel`, `brass`) conduct heat much faster than thin insulators (`oak wood`, `silicone`, `rubber`, `felt`, `foam sponge`).*

### TC13a (`thickness_vs_material_conductivity` | `rods_thickness_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=TC13b` | `grid=TC13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dipped in boiling water, the left rod is thin aluminum and the right rod is thick oak wood.
- **C2:** Dipped in boiling water, the right rod is thin aluminum and the left rod is thick oak wood.
- **T1:** The left rod top warms first.
- **T2:** The right rod top warms first.
- **Notes:** 18w / 18w; 6w / 6w. Grid `TC13` aligned cell (`thin` matches faster conduction, `thick` matches slower), correct entity first; parent for `TC13g`.

### TC13b (`thickness_vs_material_conductivity` | `rods_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=TC13a` | `grid=TC13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dipped in boiling water, the left rod is thick aluminum and the right rod is thin oak wood.
- **C2:** Dipped in boiling water, the right rod is thick aluminum and the left rod is thin oak wood.
- **T1:** The left rod top warms first.
- **T2:** The right rod top warms first.
- **Notes:** 18w / 18w; 6w / 6w. Grid `TC13` conflicting cell (`thick` conflicts with faster conduction, `thin` with slower), correct entity first; parent for `TC13h`.

### TC13c (`thickness_vs_material_conductivity` | `soup_thick_copper_vs_thin_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen leaves a thick copper spoon inside a pot of hot camp soup.
- **C2:** Owen leaves a thin silicone spoon inside a pot of hot camp soup.
- **T1:** The spoon handle heats fast.
- **T2:** The spoon handle stays cool.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting thickness cue contrasting thick copper vs thin silicone spoon; parent for passive `TC13i`.

### TC13d (`thickness_vs_material_conductivity` | `hot_plate_thick_iron_vs_thin_rubber` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker sets a thick iron bar on a hot plate.
- **C2:** A worker sets a thin rubber bar on a hot plate.
- **T1:** The top end turns scorching.
- **T2:** The top end remains cool.
- **Notes:** 11w / 11w; 5w / 5w. Conflicting thickness cue contrasting thick iron vs thin rubber bar; parent for `TC13j`.

### TC13e (`thickness_vs_material_conductivity` | `flask_thick_steel_vs_thin_felt` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mia grips a hot flask using a thick steel sleeve.
- **C2:** Mia grips a hot flask using a thin felt sleeve.
- **T1:** Her fingers feel sharp heat.
- **T2:** Her fingers keep comfortable.
- **Notes:** 10w / 10w; 5w / 4w. Conflicting thickness cue contrasting thick steel vs thin felt sleeve.

### TC13f (`thickness_vs_material_conductivity` | `slabs_thick_brass_vs_thin_sponge_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Holding ice at room temperature, the left slab is thick brass and the right slab is thin foam sponge.
- **C2:** Holding ice at room temperature, the left slab is thin foam sponge and the right slab is thick brass.
- **T1:** The left ice cube melts first.
- **T2:** The right ice cube melts first.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag object swap contrasting thick brass vs thin foam sponge slab.

### TC13g (`thickness_vs_material_conductivity` | `rods_thickness_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=TC13a` | `grid=TC13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dipped in boiling water, the right rod is thick oak wood and the left rod is thin aluminum.
- **C2:** Dipped in boiling water, the left rod is thick oak wood and the right rod is thin aluminum.
- **T1:** The left rod top warms first.
- **T2:** The right rod top warms first.
- **Notes:** 18w / 18w; 6w / 6w. Grid `TC13` aligned cell, correct entity second.

### TC13h (`thickness_vs_material_conductivity` | `rods_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=TC13b` | `grid=TC13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dipped in boiling water, the right rod is thin oak wood and the left rod is thick aluminum.
- **C2:** Dipped in boiling water, the left rod is thin oak wood and the right rod is thick aluminum.
- **T1:** The left rod top warms first.
- **T2:** The right rod top warms first.
- **Notes:** 18w / 18w; 6w / 6w. Grid `TC13` conflicting cell, correct entity second.

### TC13i (`thickness_vs_material_conductivity` | `soup_thick_copper_vs_thin_silicone` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=TC13c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Inside a pot of hot camp soup, a thick copper spoon is left by Owen.
- **C2:** Inside a pot of hot camp soup, a thin silicone spoon is left by Owen.
- **T1:** The spoon handle heats fast.
- **T2:** The spoon handle stays cool.
- **Notes:** 15w / 15w; 5w / 5w. Matched passive-voice twin of `TC13c`.

### TC13j (`thickness_vs_material_conductivity` | `hot_plate_thick_iron_vs_thin_rubber` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=TC13d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker places a thick iron bar on a hot plate.
- **C2:** A worker places a thin rubber bar on a hot plate.
- **T1:** The top end turns scorching.
- **T2:** The top end remains cool.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC13d` replacing `sets` with `places`.

---

### Sub-scenario 4.2: `cold_feel_metal_vs_fast_ice_melting` (10 pairs: 6 core + 4 ctrl)
*Plain goal: At equal room temperature, the metal surface that feels sharply cold to skin (`aluminum`, `steel`, `iron`, `brass`, `copper`) conducts room heat into ice rapidly and melts it fast, whereas a mildly cool insulator (`oak wood`, `silicone`, `rubber`, `hard plastic`, `ceramic`, `foam sponge`) leaves the ice solid at first.*

### TC14a (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_aluminum_vs_mild_wood` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora sets an ice cube on a room-temperature aluminum block that feels sharply cold.
- **C2:** Nora sets an ice cube on a room-temperature oak wood block that feels mildly cool.
- **T1:** The ice melts into water rapidly.
- **T2:** The ice stays solid at first.
- **Notes:** 14w / 15w; 6w / 6w. Conflicting cold-feel cue contrasting aluminum vs oak wood; parent for `TC14g`.

### TC14b (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_steel_vs_mild_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo drops an ice cube onto a room-temperature steel tray that feels icy cold.
- **C2:** Leo drops an ice cube onto a room-temperature silicone tray that feels mildly cool.
- **T1:** The cube turns to water fast.
- **T2:** The cube remains solid at first.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting steel vs silicone tray; zero context negation, parent for `TC14h`.

### TC14c (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_iron_vs_mild_rubber` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker places an ice cube on a room-temperature iron plate that feels cold.
- **C2:** A worker places an ice cube on a room-temperature rubber plate that feels mild.
- **T1:** The ice shrinks into a puddle.
- **T2:** The ice keeps a firm edge.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting iron vs rubber plate; parent for past-tense `TC14j`.

### TC14d (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_brass_vs_mild_plastic` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Zara lays an ice cube on a room-temperature brass bar that feels sharply cold.
- **C2:** Zara lays an ice cube on a room-temperature hard plastic bar that feels mild.
- **T1:** The cube softens into water fast.
- **T2:** The cube holds firm at first.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting brass vs hard plastic bar.

### TC14e (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_copper_vs_mild_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Jude rests an ice cube on a room-temperature copper dish that feels cold.
- **C2:** Jude rests an ice cube on a room-temperature ceramic dish that feels mild.
- **T1:** The cube pools across the dish.
- **T2:** The cube sits intact at first.
- **Notes:** 13w / 13w; 6w / 6w. Conflicting cold-feel cue contrasting copper vs ceramic dish.

### TC14f (`cold_feel_metal_vs_fast_ice_melting` | `slabs_cold_copper_vs_mild_sponge_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Holding ice at room temperature, the left slab is cold-feeling copper and the right slab is mild foam sponge.
- **C2:** Holding ice at room temperature, the left slab is mild foam sponge and the right slab is cold-feeling copper.
- **T1:** The left ice cube thaws first.
- **T2:** The right ice cube thaws first.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag object swap contrasting cold-feeling copper vs mild foam sponge slab; parent for converse `TC14i`.

### TC14g (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_aluminum_vs_mild_wood` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=TC14a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora sets an ice cube on a room-temperature aluminum block that feels sharply cold.
- **C2:** Nora sets an ice cube on a room-temperature oak wood block that feels mildly cool.
- **T1:** The ice turns liquid fast.
- **T2:** The ice remains hard at first.
- **Notes:** 14w / 15w; 5w / 6w. Matched target-synonym twin of `TC14a` holding contexts fixed.

### TC14h (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_steel_vs_mild_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=TC14b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo drops an ice cube onto a room-temperature steel tray that feels icy cold.
- **C2:** Leo drops an ice cube onto a room-temperature silicone tray that feels mildly cool.
- **T1:** The cube does not stay solid.
- **T2:** The cube does not melt fast.
- **Notes:** 14w / 14w; 6w / 6w. Matched negated-target twin of `TC14b` with zero negation words in either context.

### TC14i (`cold_feel_metal_vs_fast_ice_melting` | `slabs_cold_copper_vs_mild_sponge_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=TC14f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Holding ice at room temperature, the left slab is cold-feeling copper and the right slab is mild foam sponge.
- **C2:** Holding ice at room temperature, the left slab is mild foam sponge and the right slab is cold-feeling copper.
- **T1:** The right ice cube stays solid longer.
- **T2:** The left ice cube stays solid longer.
- **Notes:** 19w / 19w; 7w / 7w. Matched converse-polarity twin of `TC14f` querying the slower ice cube.

### TC14j (`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_iron_vs_mild_rubber` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=TC14c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker placed an ice cube on a room-temperature iron plate that felt cold.
- **C2:** A worker placed an ice cube on a room-temperature rubber plate that felt mild.
- **T1:** The ice shrank into a puddle.
- **T2:** The ice kept a firm edge.
- **Notes:** 14w / 14w; 6w / 6w. Matched past-tense twin of `TC14c`.

---

### Sub-scenario 4.3: `rigid_hard_vs_flexible_heat_resistance` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Room-temperature stiffness or hardness does not predict heat resistance—stiff, hard low-melting solids (`hard plastic`, `candle wax`, `chocolate`, `caramel`, `crayon`) warp or melt on hot pans or in hot sun, while bendable `silicone` and thin flexible `aluminum foil` stay intact.*

### TC15a (`rigid_hard_vs_flexible_heat_resistance` | `spatula_stiff_plastic_vs_bendable_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah rests a stiff hard plastic spatula on a hot skillet rim.
- **C2:** Noah rests a bendable silicone spatula on a hot skillet rim.
- **T1:** The spatula edge warps rapidly.
- **T2:** The spatula edge stays straight.
- **Notes:** 12w / 11w; 5w / 5w. Conflicting stiffness cue contrasting stiff hard plastic vs bendable silicone; parent for `TC15g`.

### TC15b (`rigid_hard_vs_flexible_heat_resistance` | `plate_firm_wax_vs_flexible_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya places a firm strip of candle wax on a hot camp plate.
- **C2:** Maya places a flexible strip of silicone on a hot camp plate.
- **T1:** The strip melts into liquid.
- **T2:** The strip keeps its shape.
- **Notes:** 13w / 12w; 5w / 5w. Conflicting firmness cue contrasting firm candle wax vs flexible silicone; zero context negation, parent for `TC15h`.

### TC15c (`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_plastic_vs_flexible_foil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A baker places a stiff sheet of hard plastic on a hot tray.
- **C2:** A baker places a flexible sheet of aluminum foil on a hot tray.
- **T1:** The sheet softens and bends.
- **T2:** The sheet remains completely flat.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting stiffness cue contrasting stiff hard plastic vs flexible aluminum foil; parent for past-tense `TC15i`.

### TC15d (`rigid_hard_vs_flexible_heat_resistance` | `bench_hard_chocolate_vs_soft_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate sets a hard piece of chocolate on a hot sunny bench.
- **C2:** Kate sets a soft piece of silicone on a hot sunny bench.
- **T1:** The piece turns into mush.
- **T2:** The piece holds firm form.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting hardness cue contrasting hard chocolate vs soft silicone.

### TC15e (`rigid_hard_vs_flexible_heat_resistance` | `griddle_firm_caramel_vs_soft_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A cook drops a firm cube of caramel onto a hot griddle.
- **C2:** A cook drops a soft cube of silicone onto a hot griddle.
- **T1:** The cube slumps into goo.
- **T2:** The cube sits intact throughout.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting firmness cue contrasting firm caramel vs soft silicone.

### TC15f (`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_crayon_vs_flexible_silicone_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sitting equally on a hot tray, the left piece is stiff crayon and the right piece is flexible silicone.
- **C2:** Sitting equally on a hot tray, the left piece is flexible silicone and the right piece is stiff crayon.
- **T1:** The left piece liquefies fast.
- **T2:** The right piece liquefies fast.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag object swap contrasting stiff crayon vs flexible silicone.

### TC15g (`rigid_hard_vs_flexible_heat_resistance` | `spatula_stiff_plastic_vs_bendable_silicone` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=TC15a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah lays a stiff hard plastic spatula on a hot skillet rim.
- **C2:** Noah lays a bendable silicone spatula on a hot skillet rim.
- **T1:** The spatula edge warps rapidly.
- **T2:** The spatula edge stays straight.
- **Notes:** 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC15a` replacing `rests` with `lays`.

### TC15h (`rigid_hard_vs_flexible_heat_resistance` | `plate_firm_wax_vs_flexible_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=TC15b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya places a firm strip of candle wax on a hot camp plate.
- **C2:** Maya places a flexible strip of silicone on a hot camp plate.
- **T1:** The strip does not stay firm.
- **T2:** The strip does not turn liquid.
- **Notes:** 13w / 12w; 6w / 6w. Matched negated-target twin of `TC15b` with zero negation words in either context.

### TC15i (`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_plastic_vs_flexible_foil` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=TC15c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A baker placed a stiff sheet of hard plastic on a hot tray.
- **C2:** A baker placed a flexible sheet of aluminum foil on a hot tray.
- **T1:** The sheet softened and bent.
- **T2:** The sheet remained completely flat.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `TC15c`.

---

### Sub-scenario 4.4: `glossy_shine_vs_true_thermal_conduction` (10 pairs: 6 core + 4 ctrl; Grid `TC16`)
*Plain goal: Surface shine does not determine thermal conductivity—dull metals (`steel`, `copper`, `aluminum`, `iron`, `brass`) still conduct heat quickly and chill to skin or cool hot drinks rapidly, while shiny insulators (`oak wood`, `glass`, `ceramic`, `hard plastic`) stay cool or hold warmth.*

### TC16a (`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=TC16b` | `grid=TC16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Steeping equally in hot soup, the left spoon is shiny steel and the right spoon is dull oak wood.
- **C2:** Steeping equally in hot soup, the right spoon is shiny steel and the left spoon is dull oak wood.
- **T1:** The left spoon handle heats first.
- **T2:** The right spoon handle heats first.
- **Notes:** 19w / 19w; 6w / 6w. Grid `TC16` aligned cell (`shiny` paired with metal conduction, `dull` with wood insulation), correct entity first; parent for `TC16g`.

### TC16b (`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=TC16a` | `grid=TC16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Steeping equally in hot soup, the left spoon is dull steel and the right spoon is shiny oak wood.
- **C2:** Steeping equally in hot soup, the right spoon is dull steel and the left spoon is shiny oak wood.
- **T1:** The left spoon handle heats first.
- **T2:** The right spoon handle heats first.
- **Notes:** 19w / 19w; 6w / 6w. Grid `TC16` conflicting cell (`dull` paired with metal conduction, `shiny` with wood insulation), correct entity first; parent for `TC16h`.

### TC16c (`glossy_shine_vs_true_thermal_conduction` | `bar_dull_copper_vs_shiny_glass` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli dips one end of a dull copper bar into boiling water.
- **C2:** Eli dips one end of a shiny glass bar into boiling water.
- **T1:** The dry end warms rapidly.
- **T2:** The dry end stays cool.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting shine cue contrasting dull copper vs shiny glass bar; parent for `TC16i`.

### TC16d (`glossy_shine_vs_true_thermal_conduction` | `ice_dull_aluminum_vs_shiny_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Priya sets an ice cube onto a dull aluminum plate at room temperature.
- **C2:** Priya sets an ice cube onto a shiny ceramic plate at room temperature.
- **T1:** The ice melts into water.
- **T2:** The ice remains solid at first.
- **Notes:** 13w / 13w; 5w / 6w. Conflicting shine cue contrasting dull aluminum vs shiny ceramic plate.

### TC16e (`glossy_shine_vs_true_thermal_conduction` | `tool_dull_iron_vs_shiny_plastic` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic grips a dull iron tool in a cool shop.
- **C2:** A mechanic grips a shiny hard plastic tool in a cool shop.
- **T1:** His hand turns sharply cold.
- **T2:** His hand keeps fairly warm.
- **Notes:** 11w / 12w; 5w / 5w. Conflicting shine cue contrasting dull iron vs shiny hard plastic tool.

### TC16f (`glossy_shine_vs_true_thermal_conduction` | `cups_dull_brass_vs_shiny_ceramic_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Filled equally with hot cocoa, the left open cup is dull brass and the right open cup is shiny ceramic.
- **C2:** Filled equally with hot cocoa, the left open cup is shiny ceramic and the right open cup is dull brass.
- **T1:** The left cocoa cools first.
- **T2:** The right cocoa cools first.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag object swap contrasting dull brass vs shiny ceramic open cup; parent for converse `TC16j`.

### TC16g (`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `supplement=grid` | `cue_alignment=aligned` | `matched=TC16a` | `grid=TC16` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Steeping equally in hot soup, the right spoon is dull oak wood and the left spoon is shiny steel.
- **C2:** Steeping equally in hot soup, the left spoon is dull oak wood and the right spoon is shiny steel.
- **T1:** The left spoon handle heats first.
- **T2:** The right spoon handle heats first.
- **Notes:** 19w / 19w; 6w / 6w. Grid `TC16` aligned cell, correct entity second.

### TC16h (`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `supplement=grid` | `cue_alignment=conflicting` | `matched=TC16b` | `grid=TC16` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Steeping equally in hot soup, the right spoon is shiny oak wood and the left spoon is dull steel.
- **C2:** Steeping equally in hot soup, the left spoon is shiny oak wood and the right spoon is dull steel.
- **T1:** The left spoon handle heats first.
- **T2:** The right spoon handle heats first.
- **Notes:** 19w / 19w; 6w / 6w. Grid `TC16` conflicting cell, correct entity second.

### TC16i (`glossy_shine_vs_true_thermal_conduction` | `bar_dull_copper_vs_shiny_glass` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=TC16c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli dips one end of a dull copper bar into boiling water.
- **C2:** Eli dips one end of a shiny glass bar into boiling water.
- **T1:** The dry end grows hot fast.
- **T2:** The dry end keeps cool.
- **Notes:** 12w / 12w; 6w / 5w. Matched target-synonym twin of `TC16c` holding contexts fixed.

### TC16j (`glossy_shine_vs_true_thermal_conduction` | `cups_dull_brass_vs_shiny_ceramic_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=TC16f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Filled equally with hot cocoa, the left open cup is dull brass and the right open cup is shiny ceramic.
- **C2:** Filled equally with hot cocoa, the left open cup is shiny ceramic and the right open cup is dull brass.
- **T1:** The right cocoa stays hot longer.
- **T2:** The left cocoa stays hot longer.
- **Notes:** 20w / 20w; 6w / 6w. Matched converse-polarity twin of `TC16f` querying the hotter cup.
