# Material dynamics: thermal_conduction_and_heat_response

Compiled release `material_dynamics_v0_1` containing **150 pairs** across **1 family**, **4 skills**, **16 sub-scenarios**, and **96 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `thermal_conduction_and_heat_response` | `solid_thermal_conduction_and_handles` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `thermal_conduction_and_heat_response` | `conductive_cooling_and_contact_melt` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `thermal_conduction_and_heat_response` | `material_softening_melting_and_heat_resistance` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `thermal_conduction_and_heat_response` | `thermal_material_dissociation` | 4 | 24 | 39 (24 + 15) | 25.00% |

## Family: `thermal_conduction_and_heat_response` (96 scenes, 150 pairs)

### TC01a (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `pot_spoon_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** On a hot stove, Maya leaves a steel spoon inside a boiling pot.

**Context2:** On a hot stove, Maya leaves an oak wood spoon inside a boiling pot.

**Target1:** The spoon handle turns painfully hot.

**Target2:** The spoon handle stays comfortably cool.

Review: 13w / 14w; 6w / 6w. Household stove contrast between steel vs oak wood spoon handle; parent for passive `TC01h`.

### TC01b (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `campfire_kettle_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Above hot campfire coals, Owen sets a kettle with an aluminum handle.

**Context2:** Above hot campfire coals, Owen sets a kettle with a silicone handle.

**Target1:** The kettle handle heats rapidly.

**Target2:** The kettle handle remains safe.

Review: 12w / 12w; 5w / 5w. Campfire kettle contrast between aluminum vs silicone handle; parent for `TC01i`.

### TC01c (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `burner_pan_iron_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A smith rests a pan with an iron handle over a hot burner.

**Context2:** A smith rests a pan with a rubber handle over a hot burner.

**Target1:** The pan handle scorches bare fingers.

**Target2:** The pan handle spares bare fingers.

Review: 13w / 13w; 6w / 6w. Workshop burner contrast between iron vs rubber pan handle.

### TC01d (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `cocoa_stirrer_copper_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a rink stand, Mia dips a copper stirrer into hot cocoa.

**Context2:** At a rink stand, Mia dips a hard plastic stirrer into hot cocoa.

**Target1:** The stirrer handle feels searing.

**Target2:** The stirrer handle feels cool.

Review: 12w / 13w; 5w / 5w. Rink-stand hot cocoa contrast between copper vs hard plastic stirrer.

### TC01e (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `broth_skimmer_aluminum_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A street vendor steeps an aluminum skimmer inside boiling broth.

**Context2:** A street vendor steeps a ceramic skimmer inside boiling broth.

**Target1:** The skimmer handle absorbs fierce heat.

**Target2:** The skimmer handle resists fierce heat.

Review: 10w / 10w; 6w / 6w. Street-cart broth contrast between aluminum vs ceramic skimmer handle.

### TC01f (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `soup_ladles_brass_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Steeping equally in hot soup, the left ladle is brass and the right ladle is hard plastic.

**Context2:** Steeping equally in hot soup, the right ladle is brass and the left ladle is hard plastic.

**Target1:** The left ladle handle warms first.

**Target2:** The right ladle handle warms first.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting brass vs hard plastic ladle; parent for `TC01g`.

### TC01g (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `soup_ladles_brass_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC01f` | parent=`TC01f`)

**Context1:** Steeping equally in hot soup, the right ladle is hard plastic and the left ladle is brass.

**Context2:** Steeping equally in hot soup, the left ladle is hard plastic and the right ladle is brass.

**Target1:** The left ladle handle warms first.

**Target2:** The right ladle handle warms first.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `TC01f`, preserving every word while naming hard plastic first.

### TC01h (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `pot_spoon_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC01a` | parent=`TC01a`)

**Context1:** Inside a boiling pot on a hot stove, a steel spoon is left by Maya.

**Context2:** Inside a boiling pot on a hot stove, an oak wood spoon is left by Maya.

**Target1:** The spoon handle turns painfully hot.

**Target2:** The spoon handle stays comfortably cool.

Review: 15w / 16w; 6w / 6w. Matched passive-voice twin of `TC01a`.

### TC01i (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `campfire_kettle_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC01b` | parent=`TC01b`)

**Context1:** Above hot campfire coals, Owen sets a kettle with an aluminum handle.

**Context2:** Above hot campfire coals, Owen sets a kettle with a silicone handle.

**Target1:** The kettle handle grows scorching.

**Target2:** The kettle handle keeps cool.

Review: 12w / 12w; 5w / 5w. Matched target-synonym twin of `TC01b` holding contexts fixed.

### TC02a (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `kettle_pad_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noah sets a hot kettle on an aluminum pad over a table.

**Context2:** Noah sets a hot kettle on a silicone pad over a table.

**Target1:** The table beneath turns hot fast.

**Target2:** The table beneath stays cool.

Review: 12w / 12w; 6w / 5w. Household table pad contrast between aluminum vs silicone; parent for `TC02g`.

### TC02b (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `mug_wrap_foil_vs_cotton_cloth` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Sara grips a boiling mug through a folded sheet of aluminum foil.

**Context2:** At camp, Sara grips a boiling mug through a folded sheet of cotton cloth.

**Target1:** Her palm feels sudden heat.

**Target2:** Her palm remains safely cool.

Review: 14w / 14w; 5w / 5w. Camp mug grip contrast between folded aluminum foil vs cotton cloth; zero context negation, parent for `TC02h`.

### TC02c (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `tray_mat_copper_vs_felt` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A baker slides a hot tray onto a thick copper mat over a bench.

**Context2:** A baker slides a hot tray onto a thick felt mat over a bench.

**Target1:** The bench top warms rapidly.

**Target2:** The bench top escapes the heat.

Review: 14w / 14w; 5w / 6w. Bakery bench mat contrast between thick copper vs felt mat.

### TC02d (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `flask_sleeve_steel_vs_leather` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a track meet, Ben lifts a hot flask inside a thin steel sleeve.

**Context2:** At a track meet, Ben lifts a hot flask inside a thin leather sleeve.

**Target1:** Heat passes through the sleeve.

**Target2:** Heat halts inside the sleeve.

Review: 14w / 14w; 5w / 5w. Track-meet flask contrast between thin steel vs leather sleeve.

### TC02e (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `pan_plate_iron_vs_cardboard` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under a hot pan, a street cook slips a flat iron plate above a crate.

**Context2:** Under a hot pan, a street cook slips a flat cardboard plate above a crate.

**Target1:** The crate surface heats fast.

**Target2:** The crate surface keeps cool.

Review: 15w / 15w; 5w / 5w. Street-cook crate contrast between flat iron vs cardboard plate.

### TC02f (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `counter_pads_copper_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under equally hot bowls on a counter, the left pad is copper and the right pad is foam sponge.

**Context2:** Under equally hot bowls on a counter, the right pad is copper and the left pad is foam sponge.

**Target1:** The left spot beneath grows hot first.

**Target2:** The right spot beneath grows hot first.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting copper vs foam sponge pad; parent for converse `TC02i`.

### TC02g (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `kettle_pad_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC02a` | parent=`TC02a`)

**Context1:** Noah places a hot kettle on an aluminum pad over a table.

**Context2:** Noah places a hot kettle on a silicone pad over a table.

**Target1:** The table beneath turns hot fast.

**Target2:** The table beneath stays cool.

Review: 12w / 12w; 6w / 5w. Matched synonym-predicate twin of `TC02a` replacing `sets` with `places`.

### TC02h (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `mug_wrap_foil_vs_cotton_cloth` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC02b` | parent=`TC02b`)

**Context1:** At camp, Sara grips a boiling mug through a folded sheet of aluminum foil.

**Context2:** At camp, Sara grips a boiling mug through a folded sheet of cotton cloth.

**Target1:** Her skin does not keep cool.

**Target2:** Her skin does not grow hot.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `TC02b` with zero negation words in either context.

### TC02i (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `counter_pads_copper_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC02f` | parent=`TC02f`)

**Context1:** Under equally hot bowls on a counter, the left pad is copper and the right pad is foam sponge.

**Context2:** Under equally hot bowls on a counter, the right pad is copper and the left pad is foam sponge.

**Target1:** The right spot beneath remains cool.

**Target2:** The left spot beneath remains cool.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `TC02f` querying the cooler counter spot.

### TC03a (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_bar_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Eli dips one end of a copper bar into boiling water.

**Context2:** Eli dips one end of an oak wood bar into boiling water.

**Target1:** The dry end warms up fast.

**Target2:** The dry end stays cool.

Review: 11w / 12w; 6w / 5w. Household boiling-water bar contrast between copper vs oak wood; parent for `TC03g`.

### TC03b (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `kettle_rod_aluminum_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Nora holds one tip of an aluminum rod inside a hot kettle.

**Context2:** At camp, Nora holds one tip of a rubber rod inside a hot kettle.

**Target1:** The outer tip grows hot quickly.

**Target2:** The outer tip remains cool.

Review: 14w / 14w; 6w / 5w. Camp kettle rod contrast between aluminum vs rubber; zero context negation, parent for `TC03h`.

### TC03c (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `hot_plate_strip_steel_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a bench, Owen places one edge of a steel strip on a hot plate.

**Context2:** At a bench, Owen places one edge of a ceramic strip on a hot plate.

**Target1:** The opposite edge turns scorching fast.

**Target2:** The opposite edge keeps cool.

Review: 15w / 15w; 6w / 5w. Workshop hot-plate contrast between steel vs ceramic strip; parent for past-tense `TC03i`.

### TC03d (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `hot_water_strip_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** By a field stand, Zara plunges one end of a brass strip into hot water.

**Context2:** By a field stand, Zara plunges one end of a hard plastic strip into hot water.

**Target1:** Heat travels along the whole strip.

**Target2:** Heat halts near the wet end.

Review: 15w / 16w; 6w / 6w. Field-stand hot-water contrast between brass vs hard plastic strip.

### TC03e (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `burner_bar_iron_vs_brick` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A vendor rests one side of an iron bar against a hot burner.

**Context2:** A vendor rests one side of a brick bar against a hot burner.

**Target1:** The far side heats within seconds.

**Target2:** The far side resists the heat.

Review: 13w / 13w; 6w / 6w. Street-vendor hot-burner contrast between iron vs brick bar.

### TC03f (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_rods_copper_vs_oak_wood_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Dipped equally into boiling water, the left rod is copper and the right rod is oak wood.

**Context2:** Dipped equally into boiling water, the right rod is copper and the left rod is oak wood.

**Target1:** The left top tip feels hot first.

**Target2:** The right top tip feels hot first.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting copper vs oak wood rods; parent for converse `TC03j`.

### TC03g (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_bar_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC03a` | parent=`TC03a`)

**Context1:** Eli lowers one end of a copper bar into boiling water.

**Context2:** Eli lowers one end of an oak wood bar into boiling water.

**Target1:** The dry end warms up fast.

**Target2:** The dry end stays cool.

Review: 11w / 12w; 6w / 5w. Matched synonym-predicate twin of `TC03a` replacing `dips` with `lowers`.

### TC03h (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `kettle_rod_aluminum_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC03b` | parent=`TC03b`)

**Context1:** At camp, Nora holds one tip of an aluminum rod inside a hot kettle.

**Context2:** At camp, Nora holds one tip of a rubber rod inside a hot kettle.

**Target1:** The outer tip does not stay cool.

**Target2:** The outer tip does not turn hot.

Review: 14w / 14w; 7w / 7w. Matched negated-target twin of `TC03b` with zero negation words in either context.

### TC03i (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `hot_plate_strip_steel_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC03c` | parent=`TC03c`)

**Context1:** At a bench, Owen placed one edge of a steel strip on a hot plate.

**Context2:** At a bench, Owen placed one edge of a ceramic strip on a hot plate.

**Target1:** The opposite edge turned scorching fast.

**Target2:** The opposite edge kept cool.

Review: 15w / 15w; 6w / 5w. Matched past-tense twin of `TC03c`.

### TC03j (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_rods_copper_vs_oak_wood_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC03f` | parent=`TC03f`)

**Context1:** Dipped equally into boiling water, the left rod is copper and the right rod is oak wood.

**Context2:** Dipped equally into boiling water, the right rod is copper and the left rod is oak wood.

**Target1:** The right top tip stays cool.

**Target2:** The left top tip stays cool.

Review: 17w / 17w; 6w / 6w. Matched converse-polarity twin of `TC03f` querying the cool rod tip.

### TC04a (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `tea_spoon_steel_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Set in hot tea, the spoon handle turns scorching within seconds.

**Context2:** Set in hot tea, the spoon handle stays cool for minutes.

**Target1:** The spoon consists of steel.

**Target2:** The spoon consists of oak wood.

Review: 11w / 11w; 5w / 6w. Reverse spoon-material diagnosis contrasting steel vs oak wood; parent for `TC04h`.

### TC04b (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `kettle_pad_aluminum_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under a hot camp kettle, a thin pad passes heat straight to the table.

**Context2:** Under a hot camp kettle, a thin pad keeps the table beneath cool.

**Target1:** The pad uses aluminum.

**Target2:** The pad uses silicone.

Review: 14w / 13w; 4w / 4w. Reverse camp-pad diagnosis contrasting aluminum vs silicone; parent for past-tense `TC04i`.

### TC04c (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `hot_plate_bar_copper_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** With one tip on a hot plate, a bar heats rapidly at its opposite tip.

**Context2:** With one tip on a hot plate, a bar stays cool at its opposite tip.

**Target1:** The hot plate heats a copper bar.

**Target2:** The hot plate heats a ceramic bar.

Review: 15w / 15w; 7w / 7w. Reverse heated-bar diagnosis contrasting copper vs ceramic.

### TC04d (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `sleeve_conductor_vs_insulator_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Held around a boiling flask, a thin sleeve sends heat straight to the hand.

**Context2:** Held around a boiling flask, a thin sleeve shields the hand from heat.

**Target1:** The sleeve carries heat easily.

**Target2:** The sleeve blocks heat well.

Review: 14w / 13w; 5w / 5w. Reverse thermal-conduction property diagnosis for an anonymous sleeve.

### TC04e (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `soup_skimmer_iron_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:7/8 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Resting in a pot of boiling soup, the skimmer handle turns too hot to touch.

**Context2:** Resting in a pot of boiling soup, the skimmer handle stays cool to touch.

**Target1:** The soup pot holds an iron skimmer.

**Target2:** The soup pot holds a hard plastic skimmer.

Review: 15w / 14w; 7w / 8w. Reverse street-soup skimmer diagnosis contrasting iron vs hard plastic.

### TC04f (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `boiling_rods_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Dipped equally in boiling water, the left rod warms fast and the right rod stays cool.

**Context2:** Dipped equally in boiling water, the right rod warms fast and the left rod stays cool.

**Target1:** The left rod is brass.

**Target2:** The right rod is brass.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) diagnosing which rod is brass; parent for `TC04g`.

### TC04g (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `boiling_rods_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC04f` | parent=`TC04f`)

**Context1:** Dipped equally in boiling water, the right rod stays cool and the left rod warms fast.

**Context2:** Dipped equally in boiling water, the left rod stays cool and the right rod warms fast.

**Target1:** The left rod is brass.

**Target2:** The right rod is brass.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `TC04f`, preserving every word while naming the cool rod first.

### TC04h (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `tea_spoon_steel_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC04a` | parent=`TC04a`)

**Context1:** Set in hot tea, the spoon handle turns scorching within seconds.

**Context2:** Set in hot tea, the spoon handle stays cool for minutes.

**Target1:** The spoon is made of steel.

**Target2:** The spoon is made of oak wood.

Review: 11w / 11w; 6w / 7w. Matched target-synonym twin of `TC04a` holding contexts fixed.

### TC04i (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `kettle_pad_aluminum_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/4 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC04b` | parent=`TC04b`)

**Context1:** Under a hot camp kettle, a thin pad passed heat straight to the table.

**Context2:** Under a hot camp kettle, a thin pad kept the table beneath cool.

**Target1:** The pad used aluminum.

**Target2:** The pad used silicone.

Review: 14w / 13w; 4w / 4w. Matched past-tense twin of `TC04b`.

### TC05a (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `block_touch_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In a cool room, Nora presses her bare palm onto a flat steel block.

**Context2:** In a cool room, Nora presses her bare palm onto a flat oak wood block.

**Target1:** The block feels sharply cold.

**Target2:** The block feels mildly cool.

Review: 14w / 15w; 5w / 5w. Cool-room contact contrast between steel vs oak wood block; parent for passive `TC05h`.

### TC05b (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `tray_wrist_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** On a cool morning at camp, Leo rests his palm on a copper tray.

**Context2:** On a cool morning at camp, Leo rests his palm on a silicone tray.

**Target1:** His palm drops warmth fast.

**Target2:** His palm retains warmth well.

Review: 14w / 14w; 5w / 5w. Cool-morning camp contrast between copper vs silicone tray; parent for `TC05i`.

### TC05c (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `shop_bar_iron_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a cool shop, a mechanic grips an iron bar with bare fingers.

**Context2:** In a cool shop, a mechanic grips a rubber bar with bare fingers.

**Target1:** His fingers turn cold quickly.

**Target2:** His fingers stay warm easily.

Review: 13w / 13w; 5w / 5w. Cool-shop contrast between iron vs rubber bar.

### TC05d (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `gym_pole_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In a cool gym, Mia holds a brass pole with bare fingers.

**Context2:** In a cool gym, Mia holds a hard plastic pole with bare fingers.

**Target1:** The pole pulls heat rapidly.

**Target2:** The pole keeps skin comfortable.

Review: 12w / 13w; 5w / 5w. Cool-gym contrast between brass vs hard plastic pole.

### TC05e (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `station_counter_aluminum_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a cool station, Omar leans his wrist on an aluminum counter.

**Context2:** At a cool station, Omar leans his wrist on a ceramic counter.

**Target1:** His skin cools down abruptly.

**Target2:** His skin remains fairly warm.

Review: 12w / 12w; 5w / 5w. Cool-station counter contrast between aluminum vs ceramic.

### TC05f (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `benches_aluminum_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Sitting indoors at room temperature, the left bench is aluminum and the right bench is hard plastic.

**Context2:** Sitting indoors at room temperature, the right bench is aluminum and the left bench is hard plastic.

**Target1:** The left bench chills bare skin faster.

**Target2:** The right bench chills bare skin faster.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting aluminum vs hard plastic bench; parent for `TC05g`.

### TC05g (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `benches_aluminum_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC05f` | parent=`TC05f`)

**Context1:** Sitting indoors at room temperature, the right bench is hard plastic and the left bench is aluminum.

**Context2:** Sitting indoors at room temperature, the left bench is hard plastic and the right bench is aluminum.

**Target1:** The left bench chills bare skin faster.

**Target2:** The right bench chills bare skin faster.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `TC05f`, preserving every word while naming hard plastic first.

### TC05h (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `block_touch_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC05a` | parent=`TC05a`)

**Context1:** In a cool room, a flat steel block is pressed by Nora's bare palm.

**Context2:** In a cool room, a flat oak wood block is pressed by Nora's bare palm.

**Target1:** The block feels sharply cold.

**Target2:** The block feels mildly cool.

Review: 14w / 15w; 5w / 5w. Matched passive-voice twin of `TC05a`.

### TC05i (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `tray_wrist_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC05b` | parent=`TC05b`)

**Context1:** On a cool morning at camp, Leo rests his palm on a copper tray.

**Context2:** On a cool morning at camp, Leo rests his palm on a silicone tray.

**Target1:** His palm loses warmth rapidly.

**Target2:** His palm keeps warmth well.

Review: 14w / 14w; 5w / 5w. Matched target-synonym twin of `TC05b` holding contexts fixed.

### TC06a (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `plate_ice_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At room temperature, Leo places an ice cube onto a flat copper plate.

**Context2:** At room temperature, Leo places an ice cube onto a flat oak wood plate.

**Target1:** The ice melts into water rapidly.

**Target2:** The ice stays solid at first.

Review: 13w / 14w; 6w / 6w. Room-temperature plate contrast between copper vs oak wood; parent for `TC06g`.

### TC06b (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `tray_ice_steel_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp at room temperature, Priya sets an ice cube onto a steel tray.

**Context2:** At camp at room temperature, Priya sets an ice cube onto a silicone tray.

**Target1:** The cube turns to water fast.

**Target2:** The cube remains solid at first.

Review: 14w / 14w; 6w / 6w. Camp tray contrast between steel vs silicone at room temperature; zero context negation, parent for `TC06h`.

### TC06c (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `slab_ice_iron_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At room temperature, a worker lays an ice cube on an iron slab.

**Context2:** At room temperature, a worker lays an ice cube on a rubber slab.

**Target1:** The ice shrinks into a puddle.

**Target2:** The ice keeps a sharp edge.

Review: 13w / 13w; 6w / 6w. Workshop slab contrast between iron vs rubber at room temperature.

### TC06d (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `bench_ice_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** By a gym bench at room temperature, Zara drops an ice cube onto brass.

**Context2:** By a gym bench at room temperature, Zara drops an ice cube onto hard plastic.

**Target1:** The cube softens into water fast.

**Target2:** The cube holds firm at first.

Review: 14w / 15w; 6w / 6w. Gym-bench contrast between brass vs hard plastic at room temperature.

### TC06e (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `dish_ice_aluminum_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a market stand at room temperature, Jude rests an ice cube on an aluminum dish.

**Context2:** At a market stand at room temperature, Jude rests an ice cube on a ceramic dish.

**Target1:** The cube pools across the dish.

**Target2:** The cube sits intact at first.

Review: 16w / 16w; 6w / 6w. Market-stand dish contrast between aluminum vs ceramic at room temperature.

### TC06f (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `blocks_ice_aluminum_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left block is aluminum and the right block is foam sponge.

**Context2:** Holding ice at room temperature, the right block is aluminum and the left block is foam sponge.

**Target1:** The left ice cube thaws first.

**Target2:** The right ice cube thaws first.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting aluminum vs foam sponge block; parent for converse `TC06i`.

### TC06g (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `plate_ice_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC06a` | parent=`TC06a`)

**Context1:** At room temperature, Leo sets an ice cube onto a flat copper plate.

**Context2:** At room temperature, Leo sets an ice cube onto a flat oak wood plate.

**Target1:** The ice melts into water rapidly.

**Target2:** The ice stays solid at first.

Review: 13w / 14w; 6w / 6w. Matched synonym-predicate twin of `TC06a` replacing `places` with `sets`.

### TC06h (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `tray_ice_steel_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC06b` | parent=`TC06b`)

**Context1:** At camp at room temperature, Priya sets an ice cube onto a steel tray.

**Context2:** At camp at room temperature, Priya sets an ice cube onto a silicone tray.

**Target1:** The cube does not keep its shape.

**Target2:** The cube does not melt right away.

Review: 14w / 14w; 7w / 7w. Matched negated-target twin of `TC06b` with zero negation words in either context.

### TC06i (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `blocks_ice_aluminum_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC06f` | parent=`TC06f`)

**Context1:** Holding ice at room temperature, the left block is aluminum and the right block is foam sponge.

**Context2:** Holding ice at room temperature, the right block is aluminum and the left block is foam sponge.

**Target1:** The right ice cube stays solid longer.

**Target2:** The left ice cube stays solid longer.

Review: 17w / 17w; 7w / 7w. Matched converse-polarity twin of `TC06f` querying the ice cube that stays solid.

### TC07a (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `tray_muffin_aluminum_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In a cool kitchen, Maya sets a hot muffin onto a bare aluminum tray.

**Context2:** In a cool kitchen, Maya sets a hot muffin onto a bare oak wood tray.

**Target1:** The muffin cools down rapidly.

**Target2:** The muffin stays warm at first.

Review: 14w / 15w; 5w / 6w. Kitchen muffin-tray contrast between aluminum vs oak wood; parent for `TC07g`.

### TC07b (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `bowl_soup_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In cool camp air, Eli ladles hot soup into an open copper bowl.

**Context2:** In cool camp air, Eli ladles hot soup into an open silicone bowl.

**Target1:** The soup loses heat rapidly.

**Target2:** The soup holds heat well.

Review: 13w / 13w; 5w / 5w. Camp soup-bowl contrast between open copper vs silicone bowl; zero context negation, parent for `TC07h`.

### TC07c (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `plate_roll_iron_vs_cardboard` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a cool shop, a baker places a hot roll onto an iron plate.

**Context2:** In a cool shop, a baker places a hot roll onto a cardboard plate.

**Target1:** The roll turns tepid quickly.

**Target2:** The roll remains hot at first.

Review: 14w / 14w; 5w / 6w. Bakery-shop plate contrast between iron vs cardboard; parent for past-tense `TC07i`.

### TC07d (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `cup_cocoa_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** By a cool field, Kate pours hot cocoa into an open brass cup.

**Context2:** By a cool field, Kate pours hot cocoa into an open hard plastic cup.

**Target1:** The cocoa grows lukewarm fast.

**Target2:** The cocoa keeps hot at first.

Review: 13w / 14w; 5w / 6w. Fieldside cocoa-cup contrast between open brass vs hard plastic cup.

### TC07e (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `mat_pie_steel_vs_felt` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** On a cool cart, a vendor rests a hot pie onto a steel mat.

**Context2:** On a cool cart, a vendor rests a hot pie onto a felt mat.

**Target1:** The pie drops warmth rapidly.

**Target2:** The pie retains warmth well.

Review: 14w / 14w; 5w / 5w. Street-cart mat contrast between steel vs felt.

### TC07f (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `mugs_tea_steel_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Filled equally with hot tea, the left open mug is steel and the right open mug is ceramic.

**Context2:** Filled equally with hot tea, the right open mug is steel and the left open mug is ceramic.

**Target1:** The left tea chills first.

**Target2:** The right tea chills first.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting open steel vs ceramic mug; parent for converse `TC07j`.

### TC07g (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `tray_muffin_aluminum_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC07a` | parent=`TC07a`)

**Context1:** In a cool kitchen, Maya places a hot muffin onto a bare aluminum tray.

**Context2:** In a cool kitchen, Maya places a hot muffin onto a bare oak wood tray.

**Target1:** The muffin cools down rapidly.

**Target2:** The muffin stays warm at first.

Review: 14w / 15w; 5w / 6w. Matched synonym-predicate twin of `TC07a` replacing `sets` with `places`.

### TC07h (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `bowl_soup_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC07b` | parent=`TC07b`)

**Context1:** In cool camp air, Eli ladles hot soup into an open copper bowl.

**Context2:** In cool camp air, Eli ladles hot soup into an open silicone bowl.

**Target1:** The soup does not keep hot.

**Target2:** The soup does not turn tepid.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `TC07b` with zero negation words in either context.

### TC07i (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `plate_roll_iron_vs_cardboard` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC07c` | parent=`TC07c`)

**Context1:** In a cool shop, a baker placed a hot roll onto an iron plate.

**Context2:** In a cool shop, a baker placed a hot roll onto a cardboard plate.

**Target1:** The roll turned tepid quickly.

**Target2:** The roll remained hot at first.

Review: 14w / 14w; 5w / 6w. Matched past-tense twin of `TC07c`.

### TC07j (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `mugs_tea_steel_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC07f` | parent=`TC07f`)

**Context1:** Filled equally with hot tea, the left open mug is steel and the right open mug is ceramic.

**Context2:** Filled equally with hot tea, the right open mug is steel and the left open mug is ceramic.

**Target1:** The right tea stays warm longer.

**Target2:** The left tea stays warm longer.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `TC07f` querying the warmer mug.

### TC08a (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_block_aluminum_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At room temperature, an ice cube placed on a flat block melts rapidly into water.

**Context2:** At room temperature, an ice cube placed on a flat block stays solid at first.

**Target1:** The block consists of aluminum.

**Target2:** The block consists of oak wood.

Review: 15w / 15w; 5w / 6w. Reverse ice-melting block diagnosis contrasting aluminum vs oak wood; parent for `TC08h`.

### TC08b (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `hall_railing_steel_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Inside a cool hallway, a railing feels sharply cold to the touch.

**Context2:** Inside a cool hallway, a railing feels mildly cool to the touch.

**Target1:** The railing uses steel.

**Target2:** The railing uses hard plastic.

Review: 12w / 12w; 4w / 5w. Reverse cool-hallway railing diagnosis contrasting steel vs hard plastic; parent for past-tense `TC08i`.

### TC08c (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `camp_mug_copper_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:7/7 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In cool camp air, hot broth inside an open mug cools down rapidly.

**Context2:** In cool camp air, hot broth inside an open mug stays hot at first.

**Target1:** The hot broth fills a copper mug.

**Target2:** The hot broth fills a ceramic mug.

Review: 13w / 14w; 7w / 7w. Reverse camp-mug cooling diagnosis contrasting copper vs ceramic.

### TC08d (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `gym_seat_conductor_vs_insulator_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** In a cool gym, a seat feels sharply cold against bare hands.

**Context2:** In a cool gym, a seat feels mildly cool against bare hands.

**Target1:** The seat conducts heat rapidly.

**Target2:** The seat resists heat flow.

Review: 12w / 12w; 5w / 5w. Reverse conductive-feel property diagnosis for an anonymous gym seat.

### TC08e (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `pie_mat_iron_vs_sponge_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/16, T:6/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** On a cool bench, a hot pie set on a flat mat loses heat rapidly.

**Context2:** On a cool bench, a hot pie set on a flat mat keeps hot at first.

**Target1:** The bench supports an iron mat.

**Target2:** The bench supports a foam sponge mat.

Review: 15w / 16w; 6w / 7w. Reverse cooling-mat diagnosis contrasting iron vs foam sponge.

### TC08f (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_blocks_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left block melts ice fast and the right block keeps ice solid.

**Context2:** Holding ice at room temperature, the right block melts ice fast and the left block keeps ice solid.

**Target1:** The left block is brass.

**Target2:** The right block is brass.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) diagnosing which block is brass; parent for `TC08g`.

### TC08g (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_blocks_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC08f` | parent=`TC08f`)

**Context1:** Holding ice at room temperature, the right block keeps ice solid and the left block melts ice fast.

**Context2:** Holding ice at room temperature, the left block keeps ice solid and the right block melts ice fast.

**Target1:** The left block is brass.

**Target2:** The right block is brass.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `TC08f`, preserving every word while naming the slower block first.

### TC08h (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_block_aluminum_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC08a` | parent=`TC08a`)

**Context1:** At room temperature, an ice cube placed on a flat block melts rapidly into water.

**Context2:** At room temperature, an ice cube placed on a flat block stays solid at first.

**Target1:** The block is made of aluminum.

**Target2:** The block is made of oak wood.

Review: 15w / 15w; 6w / 7w. Matched target-synonym twin of `TC08a` holding contexts fixed.

### TC08i (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `hall_railing_steel_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/5 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC08b` | parent=`TC08b`)

**Context1:** Inside a cool hallway, a railing felt sharply cold to the touch.

**Context2:** Inside a cool hallway, a railing felt mildly cool to the touch.

**Target1:** The railing used steel.

**Target2:** The railing used hard plastic.

Review: 12w / 12w; 4w / 5w. Matched past-tense twin of `TC08b`.

### TC09a (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `dash_chocolate_vs_chalk` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya leaves a piece of chocolate on a hot car dash.

**Context2:** Maya leaves a piece of chalk on a hot car dash.

**Target1:** The piece melts into soft mush.

**Target2:** The piece keeps its firm shape.

Review: 11w / 11w; 6w / 6w. Hot car-dash contrast between chocolate vs chalk; parent for passive `TC09h`.

### TC09b (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `rock_crayon_vs_slate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen sets a crayon stick on a hot sunny rock.

**Context2:** Owen sets a slate stick on a hot sunny rock.

**Target1:** The stick softens quickly.

**Target2:** The stick stays rigid.

Review: 10w / 10w; 4w / 4w. Sunny-rock contrast between crayon vs slate stick; parent for `TC09i`.

### TC09c (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `shelf_margarine_vs_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora leaves a cube of margarine on a warm stove shelf.

**Context2:** Nora leaves a cube of glass on a warm stove shelf.

**Target1:** The cube pools across the shelf.

**Target2:** The cube sits solid in place.

Review: 11w / 11w; 6w / 6w. Warm stove-shelf contrast between margarine vs glass.

### TC09d (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `bleacher_lip_balm_vs_brass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate sets a stick of lip balm on a hot bleacher.

**Context2:** Kate sets a stick of brass on a hot bleacher.

**Target1:** The stick liquefies into grease.

**Target2:** The stick remains hard throughout.

Review: 11w / 10w; 5w / 5w. Hot-bleacher contrast between lip balm vs brass.

### TC09e (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `heater_candle_wax_vs_granite` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker places a lump of candle wax beside a hot heater.

**Context2:** A worker places a lump of granite beside a hot heater.

**Target1:** The lump slumps down flat.

**Target2:** The lump holds crisp edges.

Review: 12w / 11w; 5w / 5w. Workshop-heater contrast between candle wax vs granite.

### TC09f (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `sun_dishes_butter_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Set equally in hot summer sun, the left dish holds cold butter and the right dish holds ceramic.

**Context2:** Set equally in hot summer sun, the left dish holds ceramic and the right dish holds cold butter.

**Target1:** The left item turns liquid.

**Target2:** The right item turns liquid.

Review: 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting cold butter vs ceramic; parent for `TC09g`.

### TC09g (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `sun_dishes_butter_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC09f` | parent=`TC09f`)

**Context1:** Set equally in hot summer sun, the right dish holds ceramic and the left dish holds cold butter.

**Context2:** Set equally in hot summer sun, the right dish holds cold butter and the left dish holds ceramic.

**Target1:** The left item turns liquid.

**Target2:** The right item turns liquid.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `TC09f`, preserving every word while naming the right dish first.

### TC09h (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `dash_chocolate_vs_chalk` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC09a` | parent=`TC09a`)

**Context1:** A piece of chocolate is left on a hot car dash by Maya.

**Context2:** A piece of chalk is left on a hot car dash by Maya.

**Target1:** The piece melts into soft mush.

**Target2:** The piece keeps its firm shape.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `TC09a`.

### TC09i (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `rock_crayon_vs_slate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC09b` | parent=`TC09b`)

**Context1:** Owen sets a crayon stick on a hot sunny rock.

**Context2:** Owen sets a slate stick on a hot sunny rock.

**Target1:** The stick turns limp quickly.

**Target2:** The stick remains rigid.

Review: 10w / 10w; 5w / 4w. Matched target-synonym twin of `TC09b` holding contexts fixed.

### TC10a (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `skillet_spatula_plastic_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noah rests a thin hard plastic spatula across a hot skillet rim.

**Context2:** Noah rests a thin silicone spatula across a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Hot skillet-rim contrast between hard plastic vs silicone; parent for `TC10g`.

### TC10b (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `tray_wrap_vs_aluminum_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Ava places a sheet of plastic wrap on a hot baking tray.

**Context2:** Ava places a sheet of aluminum foil on a hot baking tray.

**Target1:** The sheet shrivels rapidly.

**Target2:** The sheet lies flat intact.

Review: 12w / 12w; 4w / 5w. Hot baking-tray contrast between plastic wrap vs aluminum foil; zero context negation, parent for `TC10h`.

### TC10c (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `griddle_cheese_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cook drops a piece of cheese onto a hot griddle.

**Context2:** A cook drops a piece of ceramic onto a hot griddle.

**Target1:** The piece oozes across the griddle.

**Target2:** The piece keeps its crisp edges.

Review: 11w / 11w; 6w / 6w. Hot-griddle contrast between cheese vs ceramic.

### TC10d (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `camp_plate_soft_wax_vs_iron` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Jude sets a block of soft wax on a hot camp plate.

**Context2:** Jude sets a block of iron on a hot camp plate.

**Target1:** The block melts into liquid.

**Target2:** The block remains completely rigid.

Review: 12w / 11w; 5w / 5w. Camp hot-plate contrast between soft wax vs iron.

### TC10e (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `warmer_caramel_vs_steel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia places a cube of caramel on a hot food warmer.

**Context2:** Mia places a cube of steel on a hot food warmer.

**Target1:** The cube slumps into goo.

**Target2:** The cube holds sharp corners.

Review: 11w / 11w; 5w / 5w. Food-warmer contrast between caramel vs steel.

### TC10f (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `hot_plate_cups_plastic_vs_glass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Resting equally on a hot plate, the left cup is hard plastic and the right cup is glass.

**Context2:** Resting equally on a hot plate, the left cup is glass and the right cup is hard plastic.

**Target1:** The left cup deforms from heat.

**Target2:** The right cup deforms from heat.

Review: 18w / 18w; 6w / 6w. Exact word-bag object swap contrasting hard plastic vs glass cups; parent for converse `TC10i`.

### TC10g (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `skillet_spatula_plastic_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC10a` | parent=`TC10a`)

**Context1:** Noah lays a thin hard plastic spatula across a hot skillet rim.

**Context2:** Noah lays a thin silicone spatula across a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC10a` replacing `rests` with `lays`.

### TC10h (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `tray_wrap_vs_aluminum_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`TC10b` | parent=`TC10b`)

**Context1:** Ava places a sheet of plastic wrap on a hot baking tray.

**Context2:** Ava places a sheet of aluminum foil on a hot baking tray.

**Target1:** The sheet does not stay smooth.

**Target2:** The sheet does not curl up.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `TC10b` with zero negation words in either context.

### TC10i (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `hot_plate_cups_plastic_vs_glass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC10f` | parent=`TC10f`)

**Context1:** Resting equally on a hot plate, the left cup is hard plastic and the right cup is glass.

**Context2:** Resting equally on a hot plate, the left cup is glass and the right cup is hard plastic.

**Target1:** The right cup holds firm shape.

**Target2:** The left cup holds firm shape.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `TC10f` querying the intact cup.

### TC11a (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `dish_candle_wax_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo pours melted candle wax into a cool dish.

**Context2:** Leo pours warm olive oil into a cool dish.

**Target1:** The pool hardens into a firm solid.

**Target2:** The pool stays a runny liquid.

Review: 9w / 9w; 7w / 6w. Cool-dish cooling contrast between melted candle wax vs warm olive oil; parent for `TC11g`.

### TC11b (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tin_lip_balm_vs_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Priya drips melted lip balm into a cool camp tin.

**Context2:** Priya drips warm water into a cool camp tin.

**Target1:** The batch firms into a solid.

**Target2:** The batch remains a thin liquid.

Review: 10w / 9w; 6w / 6w. Camp-tin cooling contrast between melted lip balm vs warm water; zero context negation, parent for `TC11h`.

### TC11c (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tray_soft_wax_vs_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A maker spoons melted soft wax into a cool shop tray.

**Context2:** A maker spoons warm mineral oil into a cool shop tray.

**Target1:** The pool stiffens steadily.

**Target2:** The pool flows freely inside.

Review: 11w / 11w; 4w / 5w. Shop-tray cooling contrast between melted soft wax vs warm mineral oil; parent for past-tense `TC11i`.

### TC11d (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `bowl_caramel_vs_apple_juice` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zara ladles melted caramel into a cool bowl after practice.

**Context2:** Zara ladles warm apple juice into a cool bowl after practice.

**Target1:** The layer sets completely firm.

**Target2:** The layer swirls freely inside.

Review: 10w / 11w; 5w / 5w. Practice-bowl cooling contrast between melted caramel vs warm apple juice.

### TC11e (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `plate_cheese_vs_vinegar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cook tips melted cheese onto a cool flat plate.

**Context2:** A cook tips warm vinegar onto a cool flat plate.

**Target1:** The puddle solidifies quickly.

**Target2:** The puddle spreads freely.

Review: 10w / 10w; 4w / 4w. Street-plate cooling contrast between melted cheese vs warm vinegar.

### TC11f (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `cups_chocolate_vs_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Cooling equally to room temperature, the left cup holds melted chocolate and the right cup holds hot water.

**Context2:** Cooling equally to room temperature, the left cup holds hot water and the right cup holds melted chocolate.

**Target1:** The left cup turns solid.

**Target2:** The right cup turns solid.

Review: 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting melted chocolate vs hot water; parent for converse `TC11j`.

### TC11g (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `dish_candle_wax_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11a` | parent=`TC11a`)

**Context1:** Leo spoons melted candle wax into a cool dish.

**Context2:** Leo spoons warm olive oil into a cool dish.

**Target1:** The pool hardens into a firm solid.

**Target2:** The pool stays a runny liquid.

Review: 9w / 9w; 7w / 6w. Matched synonym-predicate twin of `TC11a` replacing `pours` with `spoons`.

### TC11h (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tin_lip_balm_vs_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11b` | parent=`TC11b`)

**Context1:** Priya drips melted lip balm into a cool camp tin.

**Context2:** Priya drips warm water into a cool camp tin.

**Target1:** The batch does not stay fluid.

**Target2:** The batch does not turn solid.

Review: 10w / 9w; 6w / 6w. Matched negated-target twin of `TC11b` with zero negation words in either context.

### TC11i (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tray_soft_wax_vs_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11c` | parent=`TC11c`)

**Context1:** A maker spooned melted soft wax into a cool shop tray.

**Context2:** A maker spooned warm mineral oil into a cool shop tray.

**Target1:** The pool stiffened steadily.

**Target2:** The pool flowed freely inside.

Review: 11w / 11w; 4w / 5w. Matched past-tense twin of `TC11c`.

### TC11j (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `cups_chocolate_vs_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11f` | parent=`TC11f`)

**Context1:** Cooling equally to room temperature, the left cup holds melted chocolate and the right cup holds hot water.

**Context2:** Cooling equally to room temperature, the left cup holds hot water and the right cup holds melted chocolate.

**Target1:** The right cup stays liquid.

**Target2:** The left cup stays liquid.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `TC11f` querying the liquid cup.

### TC12a (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `spatula_plastic_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/14, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Resting on a hot skillet rim, a thin spatula edge softens and bends out of shape.

**Context2:** Resting on a hot skillet rim, a thin spatula edge stays firm and straight.

**Target1:** The spatula uses hard plastic.

**Target2:** The spatula uses silicone.

Review: 16w / 14w; 5w / 4w. Reverse hot-skillet spatula diagnosis contrasting hard plastic vs silicone; parent for `TC12h`.

### TC12b (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `dash_wax_vs_chalk_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A small stick on a hot car dash melts into a greasy puddle.

**Context2:** A small stick on a hot car dash keeps its crisp solid shape.

**Target1:** The stick consists of candle wax.

**Target2:** The stick consists of chalk.

Review: 13w / 13w; 6w / 5w. Reverse car-dash stick diagnosis contrasting candle wax vs chalk; parent for past-tense `TC12i`.

### TC12c (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `camp_dish_chocolate_vs_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A warm liquid in a camp dish cools down and hardens solid.

**Context2:** A warm liquid in a camp dish cools down and stays runny.

**Target1:** The dish holds melted chocolate.

**Target2:** The dish holds cooking oil.

Review: 12w / 12w; 5w / 5w. Reverse cooling-dish diagnosis contrasting melted chocolate vs cooking oil.

### TC12d (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `bench_block_warmth_resistance_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:6/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** A small block left on a hot sunny bench melts into mush.

**Context2:** A small block left on a hot sunny bench stays crisp and firm.

**Target1:** The solid melts under mild warmth.

**Target2:** The solid resists mild warmth.

Review: 12w / 13w; 6w / 5w. Reverse mild-warmth heat-resistance diagnosis for an anonymous solid.

### TC12e (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `tray_wrap_vs_foil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A thin sheet placed on a hot baking tray shrivels and melts.

**Context2:** A thin sheet placed on a hot baking tray stays flat intact.

**Target1:** Plastic wrap covers the tray.

**Target2:** Aluminum foil covers the tray.

Review: 12w / 12w; 5w / 5w. Reverse baking-tray sheet diagnosis contrasting plastic wrap vs aluminum foil.

### TC12f (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `sun_pieces_butter_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sitting equally in hot summer sun, the left piece melts fast and the right piece stays hard.

**Context2:** Sitting equally in hot summer sun, the left piece stays hard and the right piece melts fast.

**Target1:** The left piece is cold butter.

**Target2:** The right piece is cold butter.

Review: 17w / 17w; 6w / 6w. Exact word-bag object swap diagnosing which piece is cold butter; parent for `TC12g`.

### TC12g (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `sun_pieces_butter_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC12f` | parent=`TC12f`)

**Context1:** Sitting equally in hot summer sun, the right piece stays hard and the left piece melts fast.

**Context2:** Sitting equally in hot summer sun, the right piece melts fast and the left piece stays hard.

**Target1:** The left piece is cold butter.

**Target2:** The right piece is cold butter.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `TC12f`, preserving every word while naming the right piece first.

### TC12h (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `spatula_plastic_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/14, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC12a` | parent=`TC12a`)

**Context1:** Resting on a hot skillet rim, a thin spatula edge softens and bends out of shape.

**Context2:** Resting on a hot skillet rim, a thin spatula edge stays firm and straight.

**Target1:** The spatula is made of hard plastic.

**Target2:** The spatula is made of silicone.

Review: 16w / 14w; 7w / 6w. Matched target-synonym twin of `TC12a` holding contexts fixed.

### TC12i (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `dash_wax_vs_chalk_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/5 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC12b` | parent=`TC12b`)

**Context1:** A small stick on a hot car dash melted into a greasy puddle.

**Context2:** A small stick on a hot car dash kept its crisp solid shape.

**Target1:** The stick consisted of candle wax.

**Target2:** The stick consisted of chalk.

Review: 13w / 13w; 6w / 5w. Matched past-tense twin of `TC12b`.

### TC13a (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TC13b`)

**Context1:** Dipped in boiling water, the left rod is thin aluminum and the right rod is thick oak wood.

**Context2:** Dipped in boiling water, the right rod is thin aluminum and the left rod is thick oak wood.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` aligned cell (`thin` matches faster conduction, `thick` matches slower), correct entity first; parent for `TC13g`.

### TC13b (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TC13a`)

**Context1:** Dipped in boiling water, the left rod is thick aluminum and the right rod is thin oak wood.

**Context2:** Dipped in boiling water, the right rod is thick aluminum and the left rod is thin oak wood.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` conflicting cell (`thick` conflicts with faster conduction, `thin` with slower), correct entity first; parent for `TC13h`.

### TC13c (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `soup_thick_copper_vs_thin_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen leaves a thick copper spoon inside a pot of hot camp soup.

**Context2:** Owen leaves a thin silicone spoon inside a pot of hot camp soup.

**Target1:** The spoon handle heats fast.

**Target2:** The spoon handle stays cool.

Review: 13w / 13w; 5w / 5w. Conflicting thickness cue contrasting thick copper vs thin silicone spoon; parent for passive `TC13i`.

### TC13d (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `hot_plate_thick_iron_vs_thin_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker sets a thick iron bar on a hot plate.

**Context2:** A worker sets a thin rubber bar on a hot plate.

**Target1:** The top end turns scorching.

**Target2:** The top end remains cool.

Review: 11w / 11w; 5w / 5w. Conflicting thickness cue contrasting thick iron vs thin rubber bar; parent for `TC13j`.

### TC13e (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `flask_thick_steel_vs_thin_felt` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia grips a hot flask using a thick steel sleeve.

**Context2:** Mia grips a hot flask using a thin felt sleeve.

**Target1:** Her fingers feel sharp heat.

**Target2:** Her fingers keep comfortable.

Review: 10w / 10w; 5w / 4w. Conflicting thickness cue contrasting thick steel vs thin felt sleeve.

### TC13f (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `slabs_thick_brass_vs_thin_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left slab is thick brass and the right slab is thin foam sponge.

**Context2:** Holding ice at room temperature, the left slab is thin foam sponge and the right slab is thick brass.

**Target1:** The left ice cube melts first.

**Target2:** The right ice cube melts first.

Review: 19w / 19w; 6w / 6w. Exact word-bag object swap contrasting thick brass vs thin foam sponge slab.

### TC13g (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TC13a` | parent=`TC13a`)

**Context1:** Dipped in boiling water, the right rod is thick oak wood and the left rod is thin aluminum.

**Context2:** Dipped in boiling water, the left rod is thick oak wood and the right rod is thin aluminum.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` aligned cell, correct entity second.

### TC13h (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TC13b` | parent=`TC13b`)

**Context1:** Dipped in boiling water, the right rod is thin oak wood and the left rod is thick aluminum.

**Context2:** Dipped in boiling water, the left rod is thin oak wood and the right rod is thick aluminum.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` conflicting cell, correct entity second.

### TC13i (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `soup_thick_copper_vs_thin_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC13c` | parent=`TC13c`)

**Context1:** Inside a pot of hot camp soup, a thick copper spoon is left by Owen.

**Context2:** Inside a pot of hot camp soup, a thin silicone spoon is left by Owen.

**Target1:** The spoon handle heats fast.

**Target2:** The spoon handle stays cool.

Review: 15w / 15w; 5w / 5w. Matched passive-voice twin of `TC13c`.

### TC13j (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `hot_plate_thick_iron_vs_thin_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC13d` | parent=`TC13d`)

**Context1:** A worker places a thick iron bar on a hot plate.

**Context2:** A worker places a thin rubber bar on a hot plate.

**Target1:** The top end turns scorching.

**Target2:** The top end remains cool.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC13d` replacing `sets` with `places`.

### TC14a (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_aluminum_vs_mild_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nora sets an ice cube on a room-temperature aluminum block that feels sharply cold.

**Context2:** Nora sets an ice cube on a room-temperature oak wood block that feels mildly cool.

**Target1:** The ice melts into water rapidly.

**Target2:** The ice stays solid at first.

Review: 14w / 15w; 6w / 6w. Conflicting cold-feel cue contrasting aluminum vs oak wood; parent for `TC14g`.

### TC14b (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_steel_vs_mild_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo drops an ice cube onto a room-temperature steel tray that feels icy cold.

**Context2:** Leo drops an ice cube onto a room-temperature silicone tray that feels mildly cool.

**Target1:** The cube turns to water fast.

**Target2:** The cube remains solid at first.

Review: 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting steel vs silicone tray; zero context negation, parent for `TC14h`.

### TC14c (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_iron_vs_mild_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker places an ice cube on a room-temperature iron plate that feels cold.

**Context2:** A worker places an ice cube on a room-temperature rubber plate that feels mild.

**Target1:** The ice shrinks into a puddle.

**Target2:** The ice keeps a firm edge.

Review: 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting iron vs rubber plate; parent for past-tense `TC14j`.

### TC14d (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_brass_vs_mild_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Zara lays an ice cube on a room-temperature brass bar that feels sharply cold.

**Context2:** Zara lays an ice cube on a room-temperature hard plastic bar that feels mild.

**Target1:** The cube softens into water fast.

**Target2:** The cube holds firm at first.

Review: 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting brass vs hard plastic bar.

### TC14e (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_copper_vs_mild_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Jude rests an ice cube on a room-temperature copper dish that feels cold.

**Context2:** Jude rests an ice cube on a room-temperature ceramic dish that feels mild.

**Target1:** The cube pools across the dish.

**Target2:** The cube sits intact at first.

Review: 13w / 13w; 6w / 6w. Conflicting cold-feel cue contrasting copper vs ceramic dish.

### TC14f (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `slabs_cold_copper_vs_mild_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left slab is cold-feeling copper and the right slab is mild foam sponge.

**Context2:** Holding ice at room temperature, the left slab is mild foam sponge and the right slab is cold-feeling copper.

**Target1:** The left ice cube thaws first.

**Target2:** The right ice cube thaws first.

Review: 19w / 19w; 6w / 6w. Exact word-bag object swap contrasting cold-feeling copper vs mild foam sponge slab; parent for converse `TC14i`.

### TC14g (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_aluminum_vs_mild_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC14a` | parent=`TC14a`)

**Context1:** Nora sets an ice cube on a room-temperature aluminum block that feels sharply cold.

**Context2:** Nora sets an ice cube on a room-temperature oak wood block that feels mildly cool.

**Target1:** The ice turns liquid fast.

**Target2:** The ice remains hard at first.

Review: 14w / 15w; 5w / 6w. Matched target-synonym twin of `TC14a` holding contexts fixed.

### TC14h (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_steel_vs_mild_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC14b` | parent=`TC14b`)

**Context1:** Leo drops an ice cube onto a room-temperature steel tray that feels icy cold.

**Context2:** Leo drops an ice cube onto a room-temperature silicone tray that feels mildly cool.

**Target1:** The cube does not stay solid.

**Target2:** The cube does not melt fast.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `TC14b` with zero negation words in either context.

### TC14i (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `slabs_cold_copper_vs_mild_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC14f` | parent=`TC14f`)

**Context1:** Holding ice at room temperature, the left slab is cold-feeling copper and the right slab is mild foam sponge.

**Context2:** Holding ice at room temperature, the left slab is mild foam sponge and the right slab is cold-feeling copper.

**Target1:** The right ice cube stays solid longer.

**Target2:** The left ice cube stays solid longer.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `TC14f` querying the slower ice cube.

### TC14j (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_iron_vs_mild_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC14c` | parent=`TC14c`)

**Context1:** A worker placed an ice cube on a room-temperature iron plate that felt cold.

**Context2:** A worker placed an ice cube on a room-temperature rubber plate that felt mild.

**Target1:** The ice shrank into a puddle.

**Target2:** The ice kept a firm edge.

Review: 14w / 14w; 6w / 6w. Matched past-tense twin of `TC14c`.

### TC15a (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `spatula_stiff_plastic_vs_bendable_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noah rests a stiff hard plastic spatula on a hot skillet rim.

**Context2:** Noah rests a bendable silicone spatula on a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Conflicting stiffness cue contrasting stiff hard plastic vs bendable silicone; parent for `TC15g`.

### TC15b (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `plate_firm_wax_vs_flexible_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Maya places a firm strip of candle wax on a hot camp plate.

**Context2:** Maya places a flexible strip of silicone on a hot camp plate.

**Target1:** The strip melts into liquid.

**Target2:** The strip keeps its shape.

Review: 13w / 12w; 5w / 5w. Conflicting firmness cue contrasting firm candle wax vs flexible silicone; zero context negation, parent for `TC15h`.

### TC15c (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_plastic_vs_flexible_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A baker places a stiff sheet of hard plastic on a hot tray.

**Context2:** A baker places a flexible sheet of aluminum foil on a hot tray.

**Target1:** The sheet softens and bends.

**Target2:** The sheet remains completely flat.

Review: 13w / 13w; 5w / 5w. Conflicting stiffness cue contrasting stiff hard plastic vs flexible aluminum foil; parent for past-tense `TC15i`.

### TC15d (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `bench_hard_chocolate_vs_soft_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Kate sets a hard piece of chocolate on a hot sunny bench.

**Context2:** Kate sets a soft piece of silicone on a hot sunny bench.

**Target1:** The piece turns into mush.

**Target2:** The piece holds firm form.

Review: 12w / 12w; 5w / 5w. Conflicting hardness cue contrasting hard chocolate vs soft silicone.

### TC15e (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `griddle_firm_caramel_vs_soft_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A cook drops a firm cube of caramel onto a hot griddle.

**Context2:** A cook drops a soft cube of silicone onto a hot griddle.

**Target1:** The cube slumps into goo.

**Target2:** The cube sits intact throughout.

Review: 12w / 12w; 5w / 5w. Conflicting firmness cue contrasting firm caramel vs soft silicone.

### TC15f (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_crayon_vs_flexible_silicone_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Sitting equally on a hot tray, the left piece is stiff crayon and the right piece is flexible silicone.

**Context2:** Sitting equally on a hot tray, the left piece is flexible silicone and the right piece is stiff crayon.

**Target1:** The left piece liquefies fast.

**Target2:** The right piece liquefies fast.

Review: 19w / 19w; 5w / 5w. Exact word-bag object swap contrasting stiff crayon vs flexible silicone.

### TC15g (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `spatula_stiff_plastic_vs_bendable_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC15a` | parent=`TC15a`)

**Context1:** Noah lays a stiff hard plastic spatula on a hot skillet rim.

**Context2:** Noah lays a bendable silicone spatula on a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC15a` replacing `rests` with `lays`.

### TC15h (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `plate_firm_wax_vs_flexible_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`TC15b` | parent=`TC15b`)

**Context1:** Maya places a firm strip of candle wax on a hot camp plate.

**Context2:** Maya places a flexible strip of silicone on a hot camp plate.

**Target1:** The strip does not stay firm.

**Target2:** The strip does not turn liquid.

Review: 13w / 12w; 6w / 6w. Matched negated-target twin of `TC15b` with zero negation words in either context.

### TC15i (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_plastic_vs_flexible_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC15c` | parent=`TC15c`)

**Context1:** A baker placed a stiff sheet of hard plastic on a hot tray.

**Context2:** A baker placed a flexible sheet of aluminum foil on a hot tray.

**Target1:** The sheet softened and bent.

**Target2:** The sheet remained completely flat.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `TC15c`.

### TC16a (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TC16b`)

**Context1:** Steeping equally in hot soup, the left spoon is shiny steel and the right spoon is dull oak wood.

**Context2:** Steeping equally in hot soup, the right spoon is shiny steel and the left spoon is dull oak wood.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` aligned cell (`shiny` paired with metal conduction, `dull` with wood insulation), correct entity first; parent for `TC16g`.

### TC16b (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TC16a`)

**Context1:** Steeping equally in hot soup, the left spoon is dull steel and the right spoon is shiny oak wood.

**Context2:** Steeping equally in hot soup, the right spoon is dull steel and the left spoon is shiny oak wood.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` conflicting cell (`dull` paired with metal conduction, `shiny` with wood insulation), correct entity first; parent for `TC16h`.

### TC16c (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `bar_dull_copper_vs_shiny_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Eli dips one end of a dull copper bar into boiling water.

**Context2:** Eli dips one end of a shiny glass bar into boiling water.

**Target1:** The dry end warms rapidly.

**Target2:** The dry end stays cool.

Review: 12w / 12w; 5w / 5w. Conflicting shine cue contrasting dull copper vs shiny glass bar; parent for `TC16i`.

### TC16d (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `ice_dull_aluminum_vs_shiny_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Priya sets an ice cube onto a dull aluminum plate at room temperature.

**Context2:** Priya sets an ice cube onto a shiny ceramic plate at room temperature.

**Target1:** The ice melts into water.

**Target2:** The ice remains solid at first.

Review: 13w / 13w; 5w / 6w. Conflicting shine cue contrasting dull aluminum vs shiny ceramic plate.

### TC16e (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `tool_dull_iron_vs_shiny_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A mechanic grips a dull iron tool in a cool shop.

**Context2:** A mechanic grips a shiny hard plastic tool in a cool shop.

**Target1:** His hand turns sharply cold.

**Target2:** His hand keeps fairly warm.

Review: 11w / 12w; 5w / 5w. Conflicting shine cue contrasting dull iron vs shiny hard plastic tool.

### TC16f (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `cups_dull_brass_vs_shiny_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Filled equally with hot cocoa, the left open cup is dull brass and the right open cup is shiny ceramic.

**Context2:** Filled equally with hot cocoa, the left open cup is shiny ceramic and the right open cup is dull brass.

**Target1:** The left cocoa cools first.

**Target2:** The right cocoa cools first.

Review: 20w / 20w; 5w / 5w. Exact word-bag object swap contrasting dull brass vs shiny ceramic open cup; parent for converse `TC16j`.

### TC16g (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | supplement=`grid` | grid=`TC16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TC16a` | parent=`TC16a`)

**Context1:** Steeping equally in hot soup, the right spoon is dull oak wood and the left spoon is shiny steel.

**Context2:** Steeping equally in hot soup, the left spoon is dull oak wood and the right spoon is shiny steel.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` aligned cell, correct entity second.

### TC16h (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | supplement=`grid` | grid=`TC16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TC16b` | parent=`TC16b`)

**Context1:** Steeping equally in hot soup, the right spoon is shiny oak wood and the left spoon is dull steel.

**Context2:** Steeping equally in hot soup, the left spoon is shiny oak wood and the right spoon is dull steel.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` conflicting cell, correct entity second.

### TC16i (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `bar_dull_copper_vs_shiny_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC16c` | parent=`TC16c`)

**Context1:** Eli dips one end of a dull copper bar into boiling water.

**Context2:** Eli dips one end of a shiny glass bar into boiling water.

**Target1:** The dry end grows hot fast.

**Target2:** The dry end keeps cool.

Review: 12w / 12w; 6w / 5w. Matched target-synonym twin of `TC16c` holding contexts fixed.

### TC16j (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `cups_dull_brass_vs_shiny_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC16f` | parent=`TC16f`)

**Context1:** Filled equally with hot cocoa, the left open cup is dull brass and the right open cup is shiny ceramic.

**Context2:** Filled equally with hot cocoa, the left open cup is shiny ceramic and the right open cup is dull brass.

**Target1:** The right cocoa stays hot longer.

**Target2:** The left cocoa stays hot longer.

Review: 20w / 20w; 6w / 6w. Matched converse-polarity twin of `TC16f` querying the hotter cup.
