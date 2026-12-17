# Material properties: optical_properties

Compiled release `material_properties_v0_1` containing **150 pairs** across **1 family**, **4 skills**, **16 sub-scenarios**, and **96 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `optical_properties` | `solid_transparency_translucency_and_opacity` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `optical_properties` | `liquid_gas_and_aerosol_visibility` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `optical_properties` | `surface_reflection_gloss_and_matte_finish` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `optical_properties` | `optical_properties_dissociation` | 4 | 24 | 39 (24 + 15) | 25.00% |

## Family: `optical_properties` (96 scenes, 150 pairs)

### OP01a (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `fruit_bowl_plastic_wrap_vs_foil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Nina seals a bowl of fruit under plastic wrap.

**Context2:** Nina seals a bowl of fruit under aluminum foil.

**Target1:** The fruit stays visible inside.

**Target2:** The fruit vanishes from sight.

Review: 9w / 9w; 5w / 5w. Household wrap baseline contrasting see-through plastic wrap vs opaque aluminum foil; parent for passive `OP01h`.

### OP01b (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `diagram_glass_vs_oak_door` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A printed diagram sits behind a shut door of glass.

**Context2:** A printed diagram sits behind a shut door of oak wood.

**Target1:** The diagram remains easy to read.

**Target2:** The diagram hides behind the door.

Review: 10w / 11w; 6w / 6w. Workshop cabinet baseline contrasting transparent glass vs opaque oak wood door; parent for `OP01i`.

### OP01c (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `schedule_plexiglass_vs_steel_case` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A train schedule rests inside a locked case of plexiglass.

**Context2:** A train schedule rests inside a locked case of steel.

**Target1:** The case reveals the schedule.

**Target2:** The case conceals the schedule.

Review: 10w / 10w; 5w / 5w. Station display case contrast between transparent plexiglass vs opaque steel.

### OP01d (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `beetle_jar_plastic_wrap_vs_canvas` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Toby ties plastic wrap across a jar holding beetles.

**Context2:** Toby ties canvas across a jar holding beetles.

**Target1:** The beetles show through the top.

**Target2:** The top screens out the beetles.

Review: 9w / 8w; 6w / 6w. Field jar contrast between see-through plastic wrap vs opaque canvas cover.

### OP01e (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `trophy_box_plexiglass_vs_cardboard` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A trophy stands inside a display box with a plexiglass front.

**Context2:** A trophy stands inside a display box with a cardboard front.

**Target1:** Passersby glimpse the trophy inside.

**Target2:** Passersby miss the trophy completely.

Review: 11w / 11w; 5w / 5w. Display-box visibility contrast between plexiglass vs cardboard front.

### OP01f (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `spice_lids_glass_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Capping two spice jars, the left lid is glass and the right lid is ceramic.

**Context2:** Capping two spice jars, the right lid is glass and the left lid is ceramic.

**Target1:** The left lid exposes the spices.

**Target2:** The right lid exposes the spices.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting transparent glass vs opaque ceramic jar lids; parent for `OP01g`.

### OP01g (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `spice_lids_glass_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`OP01f` | parent=`OP01f`)

**Context1:** Capping two spice jars, the right lid is ceramic and the left lid is glass.

**Context2:** Capping two spice jars, the left lid is ceramic and the right lid is glass.

**Target1:** The left lid exposes the spices.

**Target2:** The right lid exposes the spices.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `OP01f`, preserving every word while naming ceramic first.

### OP01h (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `fruit_bowl_plastic_wrap_vs_foil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`OP01a` | parent=`OP01a`)

**Context1:** A bowl of fruit is sealed under plastic wrap by Nina.

**Context2:** A bowl of fruit is sealed under aluminum foil by Nina.

**Target1:** The fruit stays visible inside.

**Target2:** The fruit vanishes from sight.

Review: 11w / 11w; 5w / 5w. Matched passive-voice twin of `OP01a` holding targets fixed.

### OP01i (skill=`solid_transparency_translucency_and_opacity` | sub=`seeing_details_through_transparent_vs_opaque_solids` | `diagram_glass_vs_oak_door` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`OP01b` | parent=`OP01b`)

**Context1:** A printed diagram sits behind a shut door of glass.

**Context2:** A printed diagram sits behind a shut door of oak wood.

**Target1:** The diagram shows plainly inside.

**Target2:** The diagram disappears behind the door.

Review: 10w / 11w; 5w / 6w. Matched target-synonym twin of `OP01b` holding contexts fixed.

### OP02a (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `flashlight_tissue_paper_vs_cardboard` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Owen tapes a single sheet of tissue paper across a lit flashlight.

**Context2:** Owen tapes a single sheet of cardboard across a lit flashlight.

**Target1:** Soft glow leaks through the sheet.

**Target2:** The sheet traps all light inside.

Review: 12w / 11w; 6w / 6w. Household flashlight baseline contrasting translucent tissue paper vs opaque cardboard; parent for `OP02g`.

### OP02b (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `street_sign_plastic_wrap_vs_wax_paper` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Hana views a distant street sign through a sheet of plastic wrap.

**Context2:** Hana views a distant street sign through a sheet of wax paper.

**Target1:** The letters stay crisp and sharp.

**Target2:** The letters blur into hazy shapes.

Review: 12w / 12w; 6w / 6w. Distant sign contrast between transparent plastic wrap vs diffusing wax paper; zero context negation, parent for `OP02h`.

### OP02c (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `clock_glass_vs_frosted_glass` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Mila peers at a wall clock through a pane of glass.

**Context2:** Mila peers at a wall clock through a pane of frosted glass.

**Target1:** The clock hands appear distinct.

**Target2:** The clock hands smear into haze.

Review: 11w / 12w; 5w / 6w. Detail-resolution contrast between transparent glass vs translucent frosted glass.

### OP02d (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `lantern_soft_wax_vs_slate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A camp lantern shines behind a thin wall of soft wax.

**Context2:** A camp lantern shines behind a thin wall of slate.

**Target1:** Warm brightness diffuses outward.

**Target2:** Darkness covers the outer face.

Review: 11w / 10w; 4w / 5w. Outdoor lantern contrast between glowing translucent soft wax vs opaque slate.

### OP02e (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `porch_lamp_paper_towel_vs_rubber` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo raises a square of paper towel before a bright porch lamp.

**Context2:** Leo raises a square of rubber before a bright porch lamp.

**Target1:** Pale light passes dimly through.

**Target2:** The square stops every ray.

Review: 12w / 11w; 5w / 5w. Diffused-light contrast between translucent paper towel vs opaque rubber.

### OP02f (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `lamp_shades_frosted_glass_vs_copper_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Covering two lit lamps, the left shade is frosted glass and the right shade is copper.

**Context2:** Covering two lit lamps, the right shade is frosted glass and the left shade is copper.

**Target1:** The left shade glows warmly.

**Target2:** The right shade glows warmly.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting translucent frosted glass vs opaque copper shades; parent for converse `OP02i`.

### OP02g (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `flashlight_tissue_paper_vs_cardboard` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`OP02a` | parent=`OP02a`)

**Context1:** Owen fastens a single sheet of tissue paper across a lit flashlight.

**Context2:** Owen fastens a single sheet of cardboard across a lit flashlight.

**Target1:** Soft glow leaks through the sheet.

**Target2:** The sheet traps all light inside.

Review: 12w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP02a` replacing `tapes` with `fastens`.

### OP02h (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `street_sign_plastic_wrap_vs_wax_paper` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`OP02b` | parent=`OP02b`)

**Context1:** Hana views a distant street sign through a sheet of plastic wrap.

**Context2:** Hana views a distant street sign through a sheet of wax paper.

**Target1:** The letters do not blur out.

**Target2:** The letters do not stay sharp.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `OP02b` with zero negation words in either context.

### OP02i (skill=`solid_transparency_translucency_and_opacity` | sub=`translucent_glow_and_blurring` | `lamp_shades_frosted_glass_vs_copper_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`OP02f` | parent=`OP02f`)

**Context1:** Covering two lit lamps, the left shade is frosted glass and the right shade is copper.

**Context2:** Covering two lit lamps, the right shade is frosted glass and the left shade is copper.

**Target1:** The right shade stays dark.

**Target2:** The left shade stays dark.

Review: 16w / 16w; 5w / 5w. Matched converse-polarity twin of `OP02f` querying which shade stays dark.

### OP03a (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `flashlight_beam_glass_vs_slate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Ravi props a square of glass upright inside a flashlight beam.

**Context2:** Ravi props a square of slate upright inside a flashlight beam.

**Target1:** Bright light reaches the wall behind.

**Target2:** Dark shade falls behind the square.

Review: 11w / 11w; 6w / 6w. Beam-passage baseline contrasting transparent glass vs opaque slate; parent for `OP03g`.

### OP03b (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `roof_panel_plexiglass_vs_vinyl_tarp` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Direct noon sunlight strikes a roof panel of plexiglass.

**Context2:** Direct noon sunlight strikes a roof panel of vinyl tarp.

**Target1:** Sunbeams travel straight onto the floor.

**Target2:** The panel throws deep shade below.

Review: 9w / 10w; 6w / 6w. Skylight shadow contrast between plexiglass vs opaque vinyl tarp; zero context negation, parent for `OP03h`.

### OP03c (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `hanging_disc_glass_vs_felt` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sonia aims a flashlight straight at a hanging disc of glass.

**Context2:** Sonia aims a flashlight straight at a hanging disc of felt.

**Target1:** The beam continues onto the fence.

**Target2:** The disc halts the beam cold.

Review: 11w / 11w; 6w / 6w. Flashlight beam contrast between glass vs opaque felt; parent for past-tense `OP03i`.

### OP03d (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `headlights_plexiglass_vs_brick_barrier` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Headlights shine directly onto a barrier of plexiglass.

**Context2:** Headlights shine directly onto a barrier of brick.

**Target1:** Glare streams past the barrier.

**Target2:** The barrier leaves darkness behind.

Review: 8w / 8w; 5w / 5w. Streetlight/headlight contrast between transparent plexiglass vs opaque brick barrier.

### OP03e (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `cabinet_shelf_glass_vs_iron` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Morning sunlight enters a cabinet with a glass shelf.

**Context2:** Morning sunlight enters a cabinet with an iron shelf.

**Target1:** Sunlight brightens the space below.

**Target2:** The shelf shadows the space below.

Review: 9w / 9w; 5w / 6w. Household shelf contrast between light-passing glass vs shadow-casting iron.

### OP03f (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `curtains_plastic_wrap_vs_leather_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Hung in direct sunlight, the left curtain is plastic wrap and the right curtain is leather.

**Context2:** Hung in direct sunlight, the right curtain is plastic wrap and the left curtain is leather.

**Target1:** The right curtain casts a dark shadow.

**Target2:** The left curtain casts a dark shadow.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting plastic wrap vs leather curtains; parent for converse `OP03j`.

### OP03g (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `flashlight_beam_glass_vs_slate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`OP03a` | parent=`OP03a`)

**Context1:** Ravi sets a square of glass upright inside a flashlight beam.

**Context2:** Ravi sets a square of slate upright inside a flashlight beam.

**Target1:** Bright light reaches the wall behind.

**Target2:** Dark shade falls behind the square.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP03a` replacing `props` with `sets`.

### OP03h (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `roof_panel_plexiglass_vs_vinyl_tarp` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:7/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP03b` | parent=`OP03b`)

**Context1:** Direct noon sunlight strikes a roof panel of plexiglass.

**Context2:** Direct noon sunlight strikes a roof panel of vinyl tarp.

**Target1:** The panel does not shade the floor.

**Target2:** Sunbeams do not cross the panel.

Review: 9w / 10w; 7w / 6w. Matched negated-target twin of `OP03b` with zero negation words in either context.

### OP03i (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `hanging_disc_glass_vs_felt` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP03c` | parent=`OP03c`)

**Context1:** Sonia aimed a flashlight straight at a hanging disc of glass.

**Context2:** Sonia aimed a flashlight straight at a hanging disc of felt.

**Target1:** The beam continued onto the fence.

**Target2:** The disc halted the beam cold.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `OP03c`.

### OP03j (skill=`solid_transparency_translucency_and_opacity` | sub=`light_beams_and_cast_shadows` | `curtains_plastic_wrap_vs_leather_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`OP03f` | parent=`OP03f`)

**Context1:** Hung in direct sunlight, the left curtain is plastic wrap and the right curtain is leather.

**Context2:** Hung in direct sunlight, the right curtain is plastic wrap and the left curtain is leather.

**Target1:** The left curtain admits direct sunlight.

**Target2:** The right curtain admits direct sunlight.

Review: 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP03f` querying which curtain admits sunlight.

### OP04a (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `patio_lid_glass_vs_oak_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Set over a sunny patio box, a lid lets bright sunlight fill the inside.

**Context2:** Set over a sunny patio box, a lid plunges the whole inside into darkness.

**Target1:** The lid consists of glass.

**Target2:** The lid consists of oak wood.

Review: 14w / 14w; 5w / 6w. Reverse material diagnosis from sunlit interior vs total darkness; parent for `OP04h`.

### OP04b (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `bulb_wrap_wax_paper_vs_foil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Wrapped over a lit bulb, a sheet glows softly while hiding the bulb outline.

**Context2:** Wrapped over a lit bulb, a sheet keeps the outside face completely dark.

**Target1:** The sheet is wax paper.

**Target2:** The sheet is aluminum foil.

Review: 14w / 13w; 5w / 5w. Reverse translucency vs opacity diagnosis contrasting wax paper vs aluminum foil; parent for past-tense `OP04i`.

### OP04c (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `hall_window_plexiglass_vs_frosted_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:4/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Viewed from across the hall, a window shows every street sign sharply.

**Context2:** Viewed from across the hall, a window glows bright while blurring every sign.

**Target1:** The window uses plexiglass.

**Target2:** The window uses frosted glass.

Review: 12w / 13w; 4w / 5w. Reverse transparent vs translucent diagnosis contrasting plexiglass vs frosted glass.

### OP04d (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `work_lamp_paper_vs_leather_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Held before a work lamp, a sheet lets a faint glow shine through.

**Context2:** Held before a work lamp, a sheet stops every ray and casts deep shade.

**Target1:** Paper forms the sheet.

**Target2:** Leather forms the sheet.

Review: 13w / 14w; 4w / 4w. Reverse workshop diagnosis contrasting translucent paper vs opaque leather.

### OP04e (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `printed_page_cover_transmission_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Resting above a printed page, a thin cover lets every word read sharply.

**Context2:** Resting above a printed page, a thin cover hides every word from sight.

**Target1:** The cover transmits sharp images.

**Target2:** The cover blocks all vision.

Review: 13w / 13w; 5w / 5w. Anonymous-substance reverse diagnosis on transparent vs opaque cover.

### OP04f (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `bulb_screens_glow_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Before a lit bulb, the front screen glows softly while the back screen stays dark.

**Context2:** Before a lit bulb, the back screen glows softly while the front screen stays dark.

**Target1:** The front screen lets light pass.

**Target2:** The back screen lets light pass.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse translucency diagnosis; parent for `OP04g`.

### OP04g (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `bulb_screens_glow_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`OP04f` | parent=`OP04f`)

**Context1:** Before a lit bulb, the back screen stays dark while the front screen glows softly.

**Context2:** Before a lit bulb, the front screen stays dark while the back screen glows softly.

**Target1:** The front screen lets light pass.

**Target2:** The back screen lets light pass.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `OP04f`, preserving every word while naming the dark screen first.

### OP04h (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `patio_lid_glass_vs_oak_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`OP04a` | parent=`OP04a`)

**Context1:** Set over a sunny patio box, a lid lets bright sunlight fill the inside.

**Context2:** Set over a sunny patio box, a lid plunges the whole inside into darkness.

**Target1:** Glass forms the lid.

**Target2:** Oak wood forms the lid.

Review: 14w / 14w; 4w / 5w. Matched target-synonym twin of `OP04a` holding contexts fixed.

### OP04i (skill=`solid_transparency_translucency_and_opacity` | sub=`reverse_solid_opacity_diagnosis` | `bulb_wrap_wax_paper_vs_foil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | control=`tense` | tense=`past` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`OP04b` | parent=`OP04b`)

**Context1:** Wrapped over a lit bulb, a sheet glowed softly while hiding the bulb outline.

**Context2:** Wrapped over a lit bulb, a sheet kept the outside face completely dark.

**Target1:** The sheet was wax paper.

**Target2:** The sheet was aluminum foil.

Review: 14w / 13w; 5w / 5w. Matched past-tense twin of `OP04b`.

### OP05a (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `coin_jar_vinegar_vs_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Eli places a coin at the base of a jar of vinegar.

**Context2:** Eli places a coin at the base of a jar of milk.

**Target1:** The coin shows from above.

**Target2:** The coin hides beneath the surface.

Review: 12w / 12w; 5w / 6w. Household submerged-object baseline contrasting vinegar vs opaque milk; parent for passive `OP05h`.

### OP05b (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `washer_cup_alcohol_vs_black_ink` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A brass washer lies submerged inside a cup of rubbing alcohol.

**Context2:** A brass washer lies submerged inside a cup of black ink.

**Target1:** The washer remains plain to see.

**Target2:** The washer vanishes into darkness.

Review: 11w / 11w; 6w / 5w. Workshop visibility contrast between rubbing alcohol vs opaque black ink; parent for `OP05i`.

### OP05c (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `pebbles_bucket_water_vs_muddy_water` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Smooth pebbles sit along the floor of a bucket of water.

**Context2:** Smooth pebbles sit along the floor of a bucket of muddy water.

**Target1:** Every pebble appears sharply below.

**Target2:** The liquid obscures every pebble.

Review: 11w / 12w; 5w / 5w. Outdoor visibility contrast between water vs opaque muddy water.

### OP05d (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `spoon_mug_iced_tea_vs_chocolate_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A metal spoon rests deep inside a mug of iced tea.

**Context2:** A metal spoon rests deep inside a mug of chocolate milk.

**Target1:** The spoon outline stays visible.

**Target2:** The spoon fades out of sight.

Review: 11w / 11w; 5w / 6w. Submerged visibility contrast between tinted transparent iced tea vs opaque chocolate milk.

### OP05e (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `marble_bottle_corn_syrup_vs_orange_juice` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A marble sinks to the base of a bottle holding corn syrup.

**Context2:** A marble sinks to the base of a bottle holding orange juice.

**Target1:** The liquid reveals the marble.

**Target2:** The liquid conceals the marble.

Review: 12w / 12w; 5w / 5w. Bottle visibility contrast between transparent corn syrup vs opaque orange juice.

### OP05f (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `rings_bowls_apple_juice_vs_black_coffee_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Submerging two rings, the left bowl holds apple juice and the right bowl holds black coffee.

**Context2:** Submerging two rings, the right bowl holds apple juice and the left bowl holds black coffee.

**Target1:** The left bowl exposes its ring.

**Target2:** The right bowl exposes its ring.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting apple juice vs opaque black coffee; parent for `OP05g`.

### OP05g (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `rings_bowls_apple_juice_vs_black_coffee_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP05f` | parent=`OP05f`)

**Context1:** Submerging two rings, the right bowl holds black coffee and the left bowl holds apple juice.

**Context2:** Submerging two rings, the left bowl holds black coffee and the right bowl holds apple juice.

**Target1:** The left bowl exposes its ring.

**Target2:** The right bowl exposes its ring.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `OP05f`, preserving every word while naming black coffee first.

### OP05h (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `coin_jar_vinegar_vs_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP05a` | parent=`OP05a`)

**Context1:** A coin is placed at the base of a jar of vinegar by Eli.

**Context2:** A coin is placed at the base of a jar of milk by Eli.

**Target1:** The coin shows from above.

**Target2:** The coin hides beneath the surface.

Review: 14w / 14w; 5w / 6w. Matched passive-voice twin of `OP05a` holding targets fixed.

### OP05i (skill=`liquid_gas_and_aerosol_visibility` | sub=`seeing_submerged_objects_in_liquids` | `washer_cup_alcohol_vs_black_ink` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP05b` | parent=`OP05b`)

**Context1:** A brass washer lies submerged inside a cup of rubbing alcohol.

**Context2:** A brass washer lies submerged inside a cup of black ink.

**Target1:** The washer stays visible inside.

**Target2:** The washer disappears from sight.

Review: 11w / 11w; 5w / 5w. Matched target-synonym twin of `OP05b` holding contexts fixed.

### OP06a (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `flashlight_pitcher_apple_vs_tomato_juice` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/6 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Devon aims a flashlight through a glass pitcher of apple juice.

**Context2:** Devon aims a flashlight through a glass pitcher of tomato juice.

**Target1:** Bright light crosses out the far side.

**Target2:** The pitcher traps the beam inside.

Review: 11w / 11w; 7w / 6w. Household light-beam contrast between apple juice vs opaque tomato juice; parent for `OP06g`.

### OP06b (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `coat_chalked_arrow_oil_vs_wet_paint` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Nora brushes a coat of cooking oil across a chalked arrow.

**Context2:** Nora brushes a coat of wet paint across a chalked arrow.

**Target1:** The arrow stays legible beneath.

**Target2:** The coat covers the arrow completely.

Review: 11w / 11w; 5w / 6w. Workshop coating contrast between transparent cooking oil vs opaque wet paint; zero context negation, parent for `OP06h`.

### OP06c (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `sunlight_bottle_cranberry_vs_molasses` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Morning sunlight strikes a glass bottle brimming with cranberry juice.

**Context2:** Morning sunlight strikes a glass bottle brimming with molasses.

**Target1:** Filtered light reaches the counter behind.

**Target2:** Dark shade falls behind the bottle.

Review: 10w / 9w; 6w / 6w. Sunlight transmission contrast between cranberry juice vs opaque molasses.

### OP06d (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `film_number_water_vs_black_ink` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Kira spreads a film of water over a printed number.

**Context2:** Kira spreads a film of black ink over a printed number.

**Target1:** The number remains easy to read.

**Target2:** The film blots out the number.

Review: 10w / 11w; 6w / 6w. Surface-film contrast between transparent water vs opaque black ink.

### OP06e (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `lantern_jar_honey_vs_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Camp lantern rays strike a jar containing honey.

**Context2:** Camp lantern rays strike a jar containing milk.

**Target1:** Warm light passes through the jar.

**Target2:** The jar blocks the rays inside.

Review: 8w / 8w; 6w / 6w. Camp lantern contrast between translucent/clear golden honey vs opaque milk.

### OP06f (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `flasks_lamp_vinegar_vs_chocolate_milk_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Set before a lamp, the left flask holds vinegar and the right flask holds chocolate milk.

**Context2:** Set before a lamp, the right flask holds vinegar and the left flask holds chocolate milk.

**Target1:** The right flask casts a dark shadow.

**Target2:** The left flask casts a dark shadow.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting vinegar vs opaque chocolate milk flasks; parent for converse `OP06i`.

### OP06g (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `flashlight_pitcher_apple_vs_tomato_juice` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP06a` | parent=`OP06a`)

**Context1:** Devon points a flashlight through a glass pitcher of apple juice.

**Context2:** Devon points a flashlight through a glass pitcher of tomato juice.

**Target1:** Bright light crosses out the far side.

**Target2:** The pitcher traps the beam inside.

Review: 11w / 11w; 7w / 6w. Matched synonym-predicate twin of `OP06a` replacing `aims` with `points`.

### OP06h (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `coat_chalked_arrow_oil_vs_wet_paint` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:7/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP06b` | parent=`OP06b`)

**Context1:** Nora brushes a coat of cooking oil across a chalked arrow.

**Context2:** Nora brushes a coat of wet paint across a chalked arrow.

**Target1:** The coat does not hide the arrow.

**Target2:** The arrow does not stay legible.

Review: 11w / 11w; 7w / 6w. Matched negated-target twin of `OP06b` with zero negation words in either context.

### OP06i (skill=`liquid_gas_and_aerosol_visibility` | sub=`light_beams_and_coatings_with_liquids` | `flasks_lamp_vinegar_vs_chocolate_milk_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP06f` | parent=`OP06f`)

**Context1:** Set before a lamp, the left flask holds vinegar and the right flask holds chocolate milk.

**Context2:** Set before a lamp, the right flask holds vinegar and the left flask holds chocolate milk.

**Target1:** The left flask lets rays pass.

**Target2:** The right flask lets rays pass.

Review: 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP06f` querying which flask lets rays pass.

### OP07a (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `valley_tower_air_vs_fog` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Air hangs across the valley between a hiker and a tower.

**Context2:** Fog hangs across the valley between a hiker and a tower.

**Target1:** The tower outline stays sharp.

**Target2:** The tower fades into haze.

Review: 11w / 11w; 5w / 5w. Valley visibility baseline contrasting invisible air vs visible fog; parent for `OP07g`.

### OP07b (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `tank_lantern_nitrogen_vs_smoke` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Inside a sealed glass tank, nitrogen surrounds a glowing lantern.

**Context2:** Inside a sealed glass tank, smoke surrounds a glowing lantern.

**Target1:** The lantern appears crisp inside.

**Target2:** A murky veil dims the lantern.

Review: 10w / 10w; 5w / 6w. Enclosed visibility contrast between invisible nitrogen vs smoky aerosol; zero context negation, parent for `OP07h`.

### OP07c (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `highway_skyline_air_vs_smog` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Air settles over the highway in front of the skyline.

**Context2:** Smog settles over the highway in front of the skyline.

**Target1:** Distant buildings stand out sharply.

**Target2:** Haze dulls the distant buildings.

Review: 10w / 10w; 5w / 5w. Highway visibility contrast between air vs smog; parent for past-tense `OP07i`.

### OP07d (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `track_sign_air_vs_dust_cloud` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A pocket of air drifts across the track ahead of the finish sign.

**Context2:** A dust cloud drifts across the track ahead of the finish sign.

**Target1:** Runners read the finish sign.

**Target2:** Runners lose sight of the sign.

Review: 13w / 12w; 5w / 6w. Track visibility contrast between invisible air vs suspended dust cloud.

### OP07e (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `dock_buoy_air_vs_mist` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A gust of air sweeps between the dock and a buoy.

**Context2:** A bank of mist sweeps between the dock and a buoy.

**Target1:** The buoy remains plain to spot.

**Target2:** The buoy softens into a blur.

Review: 11w / 11w; 6w / 6w. Waterfront visibility contrast between air vs visible mist.

### OP07f (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `boxes_carbon_dioxide_vs_exhaust_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Inside two glass boxes, the left box traps carbon dioxide and the right box traps exhaust.

**Context2:** Inside two glass boxes, the right box traps carbon dioxide and the left box traps exhaust.

**Target1:** The right box clouds the view.

**Target2:** The left box clouds the view.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting invisible carbon dioxide vs smoky exhaust; parent for converse `OP07j`.

### OP07g (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `valley_tower_air_vs_fog` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP07a` | parent=`OP07a`)

**Context1:** Air drifts across the valley between a hiker and a tower.

**Context2:** Fog drifts across the valley between a hiker and a tower.

**Target1:** The tower outline stays sharp.

**Target2:** The tower fades into haze.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `OP07a` replacing `hangs` with `drifts`.

### OP07h (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `tank_lantern_nitrogen_vs_smoke` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP07b` | parent=`OP07b`)

**Context1:** Inside a sealed glass tank, nitrogen surrounds a glowing lantern.

**Context2:** Inside a sealed glass tank, smoke surrounds a glowing lantern.

**Target1:** The lantern does not dim inside.

**Target2:** The lantern does not appear crisp.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `OP07b` with zero negation words in either context.

### OP07i (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `highway_skyline_air_vs_smog` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP07c` | parent=`OP07c`)

**Context1:** Air settled over the highway in front of the skyline.

**Context2:** Smog settled over the highway in front of the skyline.

**Target1:** Distant buildings stood out sharply.

**Target2:** Haze dulled the distant buildings.

Review: 10w / 10w; 5w / 5w. Matched past-tense twin of `OP07c`.

### OP07j (skill=`liquid_gas_and_aerosol_visibility` | sub=`invisible_gases_vs_visible_clouds_and_aerosols` | `boxes_carbon_dioxide_vs_exhaust_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP07f` | parent=`OP07f`)

**Context1:** Inside two glass boxes, the left box traps carbon dioxide and the right box traps exhaust.

**Context2:** Inside two glass boxes, the right box traps carbon dioxide and the left box traps exhaust.

**Target1:** The left box keeps a sharp view.

**Target2:** The right box keeps a sharp view.

Review: 16w / 16w; 7w / 7w. Matched converse-polarity twin of `OP07f` querying which box keeps a sharp view.

### OP08a (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `pool_pebbles_water_vs_muddy_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Looking into a shallow pool, a walker spots every pebble on the bed.

**Context2:** Looking into a shallow pool, a walker misses every pebble on the bed.

**Target1:** The pool holds water.

**Target2:** The pool holds muddy water.

Review: 13w / 13w; 4w / 5w. Reverse outdoor diagnosis from submerged pebble visibility; parent for `OP08h`.

### OP08b (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `sign_coat_oil_vs_wet_paint_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Brushed across a stenciled sign, a liquid coat leaves every letter readable.

**Context2:** Brushed across a stenciled sign, a liquid coat hides every letter beneath.

**Target1:** The coat is cooking oil.

**Target2:** The coat is wet paint.

Review: 12w / 12w; 5w / 5w. Reverse coating diagnosis contrasting cooking oil vs opaque wet paint; parent for past-tense `OP08i`.

### OP08c (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `chamber_bulb_oxygen_vs_ash_cloud_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:4/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Inside a sealed chamber, the medium lets a back bulb shine sharply through.

**Context2:** Inside a sealed chamber, the medium hides a back bulb in murky darkness.

**Target1:** The chamber contains oxygen.

**Target2:** The chamber contains an ash cloud.

Review: 13w / 13w; 4w / 6w. Reverse gas vs aerosol diagnosis contrasting invisible oxygen vs opaque ash cloud.

### OP08d (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `jar_dime_vinegar_vs_black_ink_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Poured into a jar over a dime, a liquid leaves the dime visible.

**Context2:** Poured into a jar over a dime, a liquid hides the dime completely.

**Target1:** The liquid consists of vinegar.

**Target2:** The liquid consists of black ink.

Review: 13w / 13w; 5w / 6w. Reverse liquid diagnosis contrasting transparent vinegar vs opaque black ink.

### OP08e (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `vial_beam_transmission_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`anonymous_substance`)

**Context1:** Shone into a full vial, a flashlight beam exits brightly from the far wall.

**Context2:** Shone into a full vial, a flashlight beam dies inside and casts dark shade.

**Target1:** The liquid transmits light.

**Target2:** The liquid stops light.

Review: 14w / 14w; 4w / 4w. Anonymous-substance reverse diagnosis inferring liquid light transmission from beam exit vs shadow.

### OP08f (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `mugs_keys_opacity_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`liquid` | material_evidence=`anonymous_substance`)

**Context1:** Covering matching keys, the left mug hides its key while the right mug reveals its key.

**Context2:** Covering matching keys, the right mug hides its key while the left mug reveals its key.

**Target1:** The left liquid blocks sight.

**Target2:** The right liquid blocks sight.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) anonymous reverse liquid visibility diagnosis; parent for `OP08g`.

### OP08g (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `mugs_keys_opacity_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`liquid` | material_evidence=`anonymous_substance` | matched=`OP08f` | parent=`OP08f`)

**Context1:** Covering matching keys, the right mug reveals its key while the left mug hides its key.

**Context2:** Covering matching keys, the left mug reveals its key while the right mug hides its key.

**Target1:** The left liquid blocks sight.

**Target2:** The right liquid blocks sight.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `OP08f`, preserving every word while naming the revealing mug first.

### OP08h (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `pool_pebbles_water_vs_muddy_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP08a` | parent=`OP08a`)

**Context1:** Looking into a shallow pool, a walker spots every pebble on the bed.

**Context2:** Looking into a shallow pool, a walker misses every pebble on the bed.

**Target1:** Water fills the pool.

**Target2:** Muddy water fills the pool.

Review: 13w / 13w; 4w / 5w. Matched target-synonym twin of `OP08a` holding contexts fixed.

### OP08i (skill=`liquid_gas_and_aerosol_visibility` | sub=`reverse_fluid_and_aerosol_visibility_diagnosis` | `sign_coat_oil_vs_wet_paint_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP08b` | parent=`OP08b`)

**Context1:** Brushed across a stenciled sign, a liquid coat left every letter readable.

**Context2:** Brushed across a stenciled sign, a liquid coat hid every letter beneath.

**Target1:** The coat was cooking oil.

**Target2:** The coat was wet paint.

Review: 12w / 12w; 5w / 5w. Matched past-tense twin of `OP08b`.

### OP09a (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `basin_clouds_water_vs_dry_sand` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya views the sky over a wide basin of still water.

**Context2:** Maya views the sky over a wide basin of dry sand.

**Target1:** The basin mirrors the clouds above.

**Target2:** The basin stays blank of reflections.

Review: 11w / 11w; 6w / 6w. Outdoor reflection baseline contrasting still water vs matte dry sand; parent for passive `OP09h`.

### OP09b (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `candle_sheet_foil_vs_felt` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/7 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sam stands a sheet of aluminum foil beside a lit candle.

**Context2:** Sam stands a sheet of felt beside a lit candle.

**Target1:** The sheet reflects the bright flame.

**Target2:** The sheet shows a plain dull glow.

Review: 11w / 10w; 6w / 7w. Candle reflection contrast between aluminum foil vs matte felt; parent for `OP09i`.

### OP09c (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `bulb_tray_steel_vs_cardboard` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A hanging bulb burns above a tray of steel.

**Context2:** A hanging bulb burns above a tray of cardboard.

**Target1:** The tray returns a bulb image.

**Target2:** The tray gives back only dull light.

Review: 9w / 9w; 6w / 7w. Workshop reflection contrast between steel vs matte cardboard tray.

### OP09d (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `neon_sign_wall_glass_vs_brick` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/7 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Neon storefront signs glow across from a wall of glass.

**Context2:** Neon storefront signs glow across from a wall of brick.

**Target1:** The wall echoes the glowing letters.

**Target2:** The wall breaks up the letter shapes.

Review: 10w / 10w; 6w / 7w. Streetfront reflection contrast between smooth glass vs rough brick wall.

### OP09e (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `disc_face_brass_vs_unglazed_clay` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:7/7 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A player glances down at a broad disc of brass.

**Context2:** A player glances down at a broad disc of unglazed clay.

**Target1:** The disc brings back a faint face.

**Target2:** The disc holds a plain dull look.

Review: 10w / 11w; 7w / 7w. Medal/disc reflection contrast between smooth brass vs matte unglazed clay.

### OP09f (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `tiles_lamp_plexiglass_vs_charcoal_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Beside a desk lamp, the left tile is plexiglass and the right tile is charcoal.

**Context2:** Beside a desk lamp, the right tile is plexiglass and the left tile is charcoal.

**Target1:** The left tile displays the lamp outline.

**Target2:** The right tile displays the lamp outline.

Review: 15w / 15w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting smooth plexiglass vs matte charcoal; parent for `OP09g`.

### OP09g (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `tiles_lamp_plexiglass_vs_charcoal_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP09f` | parent=`OP09f`)

**Context1:** Beside a desk lamp, the right tile is charcoal and the left tile is plexiglass.

**Context2:** Beside a desk lamp, the left tile is charcoal and the right tile is plexiglass.

**Target1:** The left tile displays the lamp outline.

**Target2:** The right tile displays the lamp outline.

Review: 15w / 15w; 7w / 7w. Strict mention-order twin of `OP09f`, preserving every word while naming charcoal first.

### OP09h (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `basin_clouds_water_vs_dry_sand` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP09a` | parent=`OP09a`)

**Context1:** The sky is viewed over a wide basin of still water by Maya.

**Context2:** The sky is viewed over a wide basin of dry sand by Maya.

**Target1:** The basin mirrors the clouds above.

**Target2:** The basin stays blank of reflections.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `OP09a` holding targets fixed.

### OP09i (skill=`surface_reflection_gloss_and_matte_finish` | sub=`mirror_like_reflections_vs_diffuse_surfaces` | `candle_sheet_foil_vs_felt` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP09b` | parent=`OP09b`)

**Context1:** Sam stands a sheet of aluminum foil beside a lit candle.

**Context2:** Sam stands a sheet of felt beside a lit candle.

**Target1:** The sheet bounces back the flame image.

**Target2:** The sheet spreads out soft plain light.

Review: 11w / 10w; 7w / 7w. Matched target-synonym twin of `OP09b` holding contexts fixed.

### OP10a (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `bench_sheet_copper_vs_burlap` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noon sunlight strikes a sheet of copper on a park bench.

**Context2:** Noon sunlight strikes a sheet of burlap on a park bench.

**Target1:** The sheet sends out bright glare.

**Target2:** The sheet stays free of glare.

Review: 11w / 11w; 6w / 6w. Park sunlight glare baseline contrasting copper vs matte burlap; parent for `OP10g`.

### OP10b (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `ceiling_spot_steel_vs_cardboard_lid` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zoe tilts a steel lid beneath a flashlight toward the ceiling.

**Context2:** Zoe tilts a cardboard lid beneath a flashlight toward the ceiling.

**Target1:** The ceiling lights up overhead.

**Target2:** The ceiling remains dim overhead.

Review: 11w / 11w; 5w / 5w. Flashlight bounce contrast between steel vs cardboard lid; zero context negation, parent for `OP10h`.

### OP10c (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `headlights_ceramic_vs_pumice` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Headlights sweep across a dry square of ceramic by the curb.

**Context2:** Headlights sweep across a dry square of pumice by the curb.

**Target1:** The square bounces a bright flash.

**Target2:** The square scatters soft even light.

Review: 11w / 11w; 6w / 6w. Curb headlight contrast between smooth glazed ceramic vs rough porous pumice.

### OP10d (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `sun_block_brass_vs_chalk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Late sun shines directly onto a block of brass on the grass.

**Context2:** Late sun shines directly onto a block of chalk on the grass.

**Target1:** The block throws harsh glare outward.

**Target2:** The block keeps a soft finish.

Review: 12w / 12w; 6w / 6w. Direct sunlight contrast between reflective brass vs matte chalk.

### OP10e (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `work_lamp_foil_vs_cotton_cloth` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A work lamp points straight at a panel of aluminum foil.

**Context2:** A work lamp points straight at a panel of cotton cloth.

**Target1:** The panel glares back sharply.

**Target2:** The panel absorbs the harsh glare.

Review: 11w / 11w; 5w / 6w. Workshop glare contrast between aluminum foil vs matte cotton cloth.

### OP10f (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `boards_sun_glass_vs_oak_wood_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Angled in bright sun, the left board is glass and the right board is oak wood.

**Context2:** Angled in bright sun, the right board is glass and the left board is oak wood.

**Target1:** The left board casts a bright beam.

**Target2:** The right board casts a bright beam.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting reflective glass vs matte oak wood boards; parent for converse `OP10i`.

### OP10g (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `bench_sheet_copper_vs_burlap` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP10a` | parent=`OP10a`)

**Context1:** Noon sunlight hits a sheet of copper on a park bench.

**Context2:** Noon sunlight hits a sheet of burlap on a park bench.

**Target1:** The sheet sends out bright glare.

**Target2:** The sheet stays free of glare.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP10a` replacing `strikes` with `hits`.

### OP10h (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `ceiling_spot_steel_vs_cardboard_lid` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP10b` | parent=`OP10b`)

**Context1:** Zoe tilts a steel lid beneath a flashlight toward the ceiling.

**Context2:** Zoe tilts a cardboard lid beneath a flashlight toward the ceiling.

**Target1:** The ceiling does not stay dim.

**Target2:** The ceiling does not light up.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `OP10b` with zero negation words in either context.

### OP10i (skill=`surface_reflection_gloss_and_matte_finish` | sub=`sunlight_glare_and_specular_flash` | `boards_sun_glass_vs_oak_wood_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`OP10f` | parent=`OP10f`)

**Context1:** Angled in bright sun, the left board is glass and the right board is oak wood.

**Context2:** Angled in bright sun, the right board is glass and the left board is oak wood.

**Target1:** The right board avoids harsh glare.

**Target2:** The left board avoids harsh glare.

Review: 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP10f` querying which board avoids glare.

### OP11a (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `wall_patch_wet_paint_vs_dry_plaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Overhead light reaches a wall patch coated in wet paint.

**Context2:** Overhead light reaches a wall patch coated in dry plaster.

**Target1:** The patch gleams with bright highlights.

**Target2:** The patch keeps a dull, sheen-free look.

Review: 10w / 10w; 6w / 7w. Workshop wall sheen baseline contrasting glossy wet paint vs matte dry plaster; parent for `OP11g`.

### OP11b (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `slate_board_oil_vs_ground_cinnamon` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/7 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under a kitchen lamp, Caleb spreads cooking oil across a slate board.

**Context2:** Under a kitchen lamp, Caleb spreads ground cinnamon across a slate board.

**Target1:** The board catches a glossy sheen.

**Target2:** The board takes a soft matte finish.

Review: 12w / 12w; 6w / 7w. Kitchen sheen contrast between cooking oil vs matte ground cinnamon; zero context negation, parent for `OP11h`.

### OP11c (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `baking_tray_honey_vs_dry_breadcrumbs` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:6/7 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sunbeams fall across a baking tray coated with honey.

**Context2:** Sunbeams fall across a baking tray coated with dry breadcrumbs.

**Target1:** The tray shines under the sun.

**Target2:** The tray stays dull under the sun.

Review: 9w / 10w; 6w / 7w. Kitchen sheen contrast between glossy honey vs matte dry breadcrumbs; parent for past-tense `OP11i`.

### OP11d (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `pavement_motor_oil_vs_sawdust` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Streetlights shine down on pavement covered with motor oil.

**Context2:** Streetlights shine down on pavement covered with sawdust.

**Target1:** The pavement glistens under the lamps.

**Target2:** The pavement remains muted and dull.

Review: 9w / 8w; 6w / 6w. Streetlight sheen contrast between glossy motor oil vs matte sawdust.

### OP11e (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `stone_step_maple_syrup_vs_flour` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Morning light lands on a stone step coated with maple syrup.

**Context2:** Morning light lands on a stone step coated with flour.

**Target1:** The step picks up bright highlights.

**Target2:** The step loses any bright sheen.

Review: 11w / 10w; 6w / 6w. Outdoor step sheen contrast between glossy maple syrup vs matte flour.

### OP11f (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `tiles_cooking_oil_vs_chalk_dust_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under shop lights, the left tile holds cooking oil and the right tile holds chalk dust.

**Context2:** Under shop lights, the right tile holds cooking oil and the left tile holds chalk dust.

**Target1:** The left tile displays a slick sheen.

**Target2:** The right tile displays a slick sheen.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting glossy cooking oil vs matte chalk dust; parent for converse `OP11j`.

### OP11g (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `wall_patch_wet_paint_vs_dry_plaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP11a` | parent=`OP11a`)

**Context1:** Overhead light touches a wall patch coated in wet paint.

**Context2:** Overhead light touches a wall patch coated in dry plaster.

**Target1:** The patch gleams with bright highlights.

**Target2:** The patch keeps a dull, sheen-free look.

Review: 10w / 10w; 6w / 7w. Matched synonym-predicate twin of `OP11a` replacing `reaches` with `touches`.

### OP11h (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `slate_board_oil_vs_ground_cinnamon` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP11b` | parent=`OP11b`)

**Context1:** Under a kitchen lamp, Caleb spreads cooking oil across a slate board.

**Context2:** Under a kitchen lamp, Caleb spreads ground cinnamon across a slate board.

**Target1:** The board does not look matte.

**Target2:** The board does not look glossy.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `OP11b` with zero negation words in either context.

### OP11i (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `baking_tray_honey_vs_dry_breadcrumbs` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:6/7 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP11c` | parent=`OP11c`)

**Context1:** Sunbeams fell across a baking tray coated with honey.

**Context2:** Sunbeams fell across a baking tray coated with dry breadcrumbs.

**Target1:** The tray shone under the sun.

**Target2:** The tray stayed dull under the sun.

Review: 9w / 10w; 6w / 7w. Matched past-tense twin of `OP11c`.

### OP11j (skill=`surface_reflection_gloss_and_matte_finish` | sub=`wet_and_oily_sheen_vs_dry_matte_surfaces` | `tiles_cooking_oil_vs_chalk_dust_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP11f` | parent=`OP11f`)

**Context1:** Under shop lights, the left tile holds cooking oil and the right tile holds chalk dust.

**Context2:** Under shop lights, the right tile holds cooking oil and the left tile holds chalk dust.

**Target1:** The right tile looks dry and matte.

**Target2:** The left tile looks dry and matte.

Review: 16w / 16w; 7w / 7w. Matched converse-polarity twin of `OP11f` querying which tile looks matte.

### OP12a (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `square_glare_steel_vs_felt_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tilted beneath a flashlight, a square sends a bright glare spot onto the wall.

**Context2:** Tilted beneath a flashlight, a square scatters soft light across its own face.

**Target1:** The square consists of steel.

**Target2:** The square consists of felt.

Review: 14w / 13w; 5w / 5w. Reverse workshop diagnosis from flashlight glare spot vs diffuse light; parent for `OP12h`.

### OP12b (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `wall_sheen_wet_paint_vs_plaster_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under a ceiling bulb, a coated wall shines with crisp bright highlights.

**Context2:** Under a ceiling bulb, a coated wall stays completely dull and muted.

**Target1:** The wall coating is wet paint.

**Target2:** The wall coating is dry plaster.

Review: 12w / 12w; 6w / 6w. Reverse coating diagnosis contrasting glossy wet paint vs dull dry plaster; parent for past-tense `OP12i`.

### OP12c (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `tray_leaves_water_vs_sand_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Set outdoors under trees, a shallow tray mirrors green leaves on its top.

**Context2:** Set outdoors under trees, a shallow tray shows no mirrored leaves at all.

**Target1:** The tray holds still water.

**Target2:** The tray holds dry sand.

Review: 13w / 13w; 5w / 5w. Reverse outdoor reflection diagnosis contrasting still water vs dry sand.

### OP12d (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `block_sun_brass_vs_chalk_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Lying in direct sunlight, a small block flashes glare toward passing runners.

**Context2:** Lying in direct sunlight, a small block stays soft and free of glare.

**Target1:** Brass makes up the block.

**Target2:** Chalk makes up the block.

Review: 12w / 13w; 5w / 5w. Reverse sunlight glare diagnosis contrasting brass vs matte chalk.

### OP12e (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `streetlamp_sign_finish_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Aimed under a streetlamp, a sign throws sharp light straight back at drivers.

**Context2:** Aimed under a streetlamp, a sign softens the lamp glow across its face.

**Target1:** The sign uses a glossy finish.

**Target2:** The sign uses a matte finish.

Review: 13w / 13w; 6w / 6w. Anonymous-substance reverse diagnosis inferring glossy vs matte sign finish.

### OP12f (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `covers_lamp_glossy_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Under a bench lamp, the front cover reflects the bulb while the back cover stays dull.

**Context2:** Under a bench lamp, the back cover reflects the bulb while the front cover stays dull.

**Target1:** The front cover has a shiny surface.

**Target2:** The back cover has a shiny surface.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse reflection diagnosis; parent for `OP12g`.

### OP12g (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `covers_lamp_glossy_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`OP12f` | parent=`OP12f`)

**Context1:** Under a bench lamp, the back cover stays dull while the front cover reflects the bulb.

**Context2:** Under a bench lamp, the front cover stays dull while the back cover reflects the bulb.

**Target1:** The front cover has a shiny surface.

**Target2:** The back cover has a shiny surface.

Review: 16w / 16w; 7w / 7w. Strict mention-order twin of `OP12f`, preserving every word while naming the dull cover first.

### OP12h (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `square_glare_steel_vs_felt_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP12a` | parent=`OP12a`)

**Context1:** Tilted beneath a flashlight, a square sends a bright glare spot onto the wall.

**Context2:** Tilted beneath a flashlight, a square scatters soft light across its own face.

**Target1:** Steel forms the square.

**Target2:** Felt forms the square.

Review: 14w / 13w; 4w / 4w. Matched target-synonym twin of `OP12a` holding contexts fixed.

### OP12i (skill=`surface_reflection_gloss_and_matte_finish` | sub=`reverse_reflection_and_matte_diagnosis` | `wall_sheen_wet_paint_vs_plaster_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP12b` | parent=`OP12b`)

**Context1:** Under a ceiling bulb, a coated wall shone with crisp bright highlights.

**Context2:** Under a ceiling bulb, a coated wall stayed completely dull and muted.

**Target1:** The wall coating was wet paint.

**Target2:** The wall coating was dry plaster.

Review: 12w / 12w; 6w / 6w. Matched past-tense twin of `OP12b`.

### OP13a (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `cover_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`OP13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`OP13b`)

**Context1:** Over two photos, the left cover is thin plastic wrap and the right cover is heavy slate.

**Context2:** Over two photos, the right cover is thin plastic wrap and the left cover is heavy slate.

**Target1:** The left cover reveals its photo.

**Target2:** The right cover reveals its photo.

Review: 17w / 17w; 6w / 6w. Grid `OP13` aligned cell (`thin` aligns with revealing, `heavy` with hiding), correct entity first; parent for `OP13g`.

### OP13b (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `cover_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`OP13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`OP13a`)

**Context1:** Over two photos, the left cover is heavy glass and the right cover is thin aluminum foil.

**Context2:** Over two photos, the right cover is heavy glass and the left cover is thin aluminum foil.

**Target1:** The left cover reveals its photo.

**Target2:** The right cover reveals its photo.

Review: 17w / 17w; 6w / 6w. Grid `OP13` conflicting cell (`heavy` conflicts with revealing, `thin` with hiding), correct entity first; parent for `OP13h`.

### OP13c (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `trail_map_hard_glass_vs_soft_felt` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Farah places a hard square of glass over a trail map.

**Context2:** Farah places a soft square of felt over a trail map.

**Target1:** The map stays readable below.

**Target2:** The map hides under the square.

Review: 11w / 11w; 5w / 6w. Outdoor conflicting dissociation contrasting hard transparent glass vs soft opaque felt; parent for passive `OP13i`.

### OP13d (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `beam_heavy_plexiglass_vs_light_cardboard` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A flashlight beam strikes a heavy panel of plexiglass.

**Context2:** A flashlight beam strikes a light panel of cardboard.

**Target1:** The beam crosses to the far wall.

**Target2:** The panel stops the beam cold.

Review: 9w / 9w; 7w / 6w. Conflicting dissociation contrasting heavy transparent plexiglass vs light opaque cardboard; parent for `OP13j`.

### OP13e (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `whistle_solid_glass_vs_black_ink` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A small whistle sits under a solid block of glass.

**Context2:** A small whistle sits under a puddle of black ink.

**Target1:** The whistle shows from above.

**Target2:** The whistle vanishes from sight.

Review: 10w / 10w; 5w / 5w. State-vs-opacity dissociation contrasting solid transparent glass vs liquid opaque black ink.

### OP13f (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `crate_sturdy_plexiglass_vs_flimsy_burlap` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sunlight reaches a sturdy cover of plexiglass on a crate.

**Context2:** Sunlight reaches a flimsy cover of burlap on a crate.

**Target1:** Bright rays enter the crate.

**Target2:** The cover shades the crate.

Review: 10w / 10w; 5w / 5w. Conflicting dissociation contrasting sturdy transparent plexiglass vs flimsy opaque burlap.

### OP13g (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `cover_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`OP13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`OP13a` | parent=`OP13a`)

**Context1:** Over two photos, the right cover is heavy slate and the left cover is thin plastic wrap.

**Context2:** Over two photos, the left cover is heavy slate and the right cover is thin plastic wrap.

**Target1:** The left cover reveals its photo.

**Target2:** The right cover reveals its photo.

Review: 17w / 17w; 6w / 6w. Grid `OP13` aligned mention-order twin of `OP13a`, preserving every word while naming thin plastic wrap second.

### OP13h (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `cover_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`OP13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`OP13b` | parent=`OP13b`)

**Context1:** Over two photos, the right cover is thin aluminum foil and the left cover is heavy glass.

**Context2:** Over two photos, the left cover is thin aluminum foil and the right cover is heavy glass.

**Target1:** The left cover reveals its photo.

**Target2:** The right cover reveals its photo.

Review: 17w / 17w; 6w / 6w. Grid `OP13` conflicting mention-order twin of `OP13b`, preserving every word while naming heavy glass second.

### OP13i (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `trail_map_hard_glass_vs_soft_felt` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP13c` | parent=`OP13c`)

**Context1:** A hard square of glass is placed over a trail map by Farah.

**Context2:** A soft square of felt is placed over a trail map by Farah.

**Target1:** The map stays readable below.

**Target2:** The map hides under the square.

Review: 13w / 13w; 5w / 6w. Matched passive-voice twin of `OP13c` holding targets fixed.

### OP13j (skill=`optical_properties_dissociation` | sub=`solid_or_heavy_cue_vs_transparency` | `beam_heavy_plexiglass_vs_light_cardboard` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP13d` | parent=`OP13d`)

**Context1:** A flashlight beam hits a heavy panel of plexiglass.

**Context2:** A flashlight beam hits a light panel of cardboard.

**Target1:** The beam crosses to the far wall.

**Target2:** The panel stops the beam cold.

Review: 9w / 9w; 7w / 6w. Matched synonym-predicate twin of `OP13d` replacing `strikes` with `hits`.

### OP14a (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `beam_red_cranberry_vs_white_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A flashlight beam enters a jar of red cranberry juice.

**Context2:** A flashlight beam enters a jar of white milk.

**Target1:** Bright light reaches the wall behind.

**Target2:** Dark shade falls behind the jar.

Review: 10w / 9w; 6w / 6w. Color-vs-opacity dissociation contrasting red cranberry juice vs white milk; parent for `OP14g`.

### OP14b (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `key_amber_apple_juice_vs_white_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A brass key rests on the base of a cup of amber apple juice.

**Context2:** A brass key rests on the base of a cup of white milk.

**Target1:** The key stays visible below.

**Target2:** The key disappears from sight.

Review: 14w / 13w; 5w / 5w. Submerged-key dissociation contrasting amber apple juice vs white milk; zero context negation, parent for `OP14h`.

### OP14c (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `jar_golden_honey_vs_white_flour` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noon sun touches a jar containing golden honey.

**Context2:** Noon sun touches a jar containing white flour.

**Target1:** Warm glow exits the far side.

**Target2:** The jar traps all rays inside.

Review: 8w / 8w; 6w / 6w. Sun-transmission dissociation contrasting golden honey vs opaque white flour; parent for past-tense `OP14j`.

### OP14d (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `coin_brown_iced_tea_vs_white_baking_soda` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A stamped coin sits inside a bowl of brown iced tea.

**Context2:** A stamped coin sits inside a bowl of white baking soda.

**Target1:** The coin remains plain to see.

**Target2:** The bowl hides the coin completely.

Review: 11w / 11w; 6w / 6w. Color-vs-opacity dissociation contrasting brown iced tea vs opaque white baking soda.

### OP14e (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `lamp_yellow_oil_vs_white_powdered_sugar` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A lamp shines straight at a jar of yellow cooking oil.

**Context2:** A lamp shines straight at a jar of white powdered sugar.

**Target1:** Light continues through the jar.

**Target2:** The jar stops every ray.

Review: 11w / 11w; 5w / 5w. Lamp-beam dissociation contrasting yellow cooking oil vs white powdered sugar.

### OP14f (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `stamps_golden_honey_vs_white_milk_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Over two stamps, the left dish holds golden honey and the right dish holds white milk.

**Context2:** Over two stamps, the right dish holds golden honey and the left dish holds white milk.

**Target1:** The left dish exposes its stamp.

**Target2:** The right dish exposes its stamp.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting golden honey vs white milk; parent for converse `OP14i`.

### OP14g (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `beam_red_cranberry_vs_white_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP14a` | parent=`OP14a`)

**Context1:** A flashlight beam enters a jar of red cranberry juice.

**Context2:** A flashlight beam enters a jar of white milk.

**Target1:** The beam crosses onto the wall.

**Target2:** The jar casts shade behind.

Review: 10w / 9w; 6w / 5w. Matched target-synonym twin of `OP14a` holding contexts fixed.

### OP14h (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `key_amber_apple_juice_vs_white_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP14b` | parent=`OP14b`)

**Context1:** A brass key rests on the base of a cup of amber apple juice.

**Context2:** A brass key rests on the base of a cup of white milk.

**Target1:** The key does not vanish below.

**Target2:** The key does not stay visible.

Review: 14w / 13w; 6w / 6w. Matched negated-target twin of `OP14b` with zero negation words in either context.

### OP14i (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `stamps_golden_honey_vs_white_milk_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`OP14f` | parent=`OP14f`)

**Context1:** Over two stamps, the left dish holds golden honey and the right dish holds white milk.

**Context2:** Over two stamps, the right dish holds golden honey and the left dish holds white milk.

**Target1:** The right dish conceals its stamp.

**Target2:** The left dish conceals its stamp.

Review: 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP14f` querying which dish conceals its stamp.

### OP14j (skill=`optical_properties_dissociation` | sub=`pale_and_tinted_color_vs_opacity` | `jar_golden_honey_vs_white_flour` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP14c` | parent=`OP14c`)

**Context1:** Noon sun touched a jar containing golden honey.

**Context2:** Noon sun touched a jar containing white flour.

**Target1:** Warm glow exited the far side.

**Target2:** The jar trapped all rays inside.

Review: 8w / 8w; 6w / 6w. Matched past-tense twin of `OP14c`.

### OP15a (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `date_thick_glass_vs_thin_wet_paint` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A printed date sits beneath a thick block of glass.

**Context2:** A printed date sits beneath a thin coat of wet paint.

**Target1:** The date remains easy to read.

**Target2:** The date hides beneath the surface.

Review: 10w / 11w; 6w / 6w. Depth-vs-opacity dissociation contrasting thick glass vs thin wet paint; parent for `OP15g`.

### OP15b (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `coin_deep_water_vs_thin_popcorn_kernels` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A silver coin rests under a deep pool of water.

**Context2:** A silver coin rests under a thin layer of popcorn kernels.

**Target1:** The coin stays plain to see.

**Target2:** The coin vanishes from view.

Review: 10w / 11w; 6w / 5w. Depth-vs-opacity dissociation contrasting deep water vs thin opaque popcorn kernels; zero context negation, parent for `OP15h`.

### OP15c (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `headlights_thick_plexiglass_vs_thin_foil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Headlights strike a thick pane of plexiglass at the tollbooth.

**Context2:** Headlights strike a thin sheet of aluminum foil at the tollbooth.

**Target1:** Bright rays travel straight past.

**Target2:** The barrier halts the beam.

Review: 10w / 11w; 5w / 5w. Tollbooth dissociation contrasting thick plexiglass vs thin aluminum foil; parent for past-tense `OP15i`.

### OP15d (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `pebbles_deep_vinegar_vs_shallow_black_ink` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Pebbles lie inside a deep jar of vinegar.

**Context2:** Pebbles lie inside a shallow jar of black ink.

**Target1:** Every pebble shows distinctly below.

**Target2:** The liquid obscures every pebble.

Review: 8w / 9w; 5w / 5w. Liquid-depth dissociation contrasting deep vinegar vs shallow black ink.

### OP15e (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `finish_line_deep_air_vs_thin_smoke` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A deep pocket of air separates a runner from the finish line.

**Context2:** A thin drift of smoke separates a runner from the finish line.

**Target1:** The line appears crisp ahead.

**Target2:** Haze blurs the finish line.

Review: 12w / 12w; 5w / 5w. Depth-vs-aerosol dissociation contrasting deep invisible air vs thin visible smoke.

### OP15f (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `arrows_thick_glass_vs_thin_leather_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Covering two painted arrows, the front layer is thick glass and the back layer is thin leather.

**Context2:** Covering two painted arrows, the back layer is thick glass and the front layer is thin leather.

**Target1:** The back layer blocks its arrow.

**Target2:** The front layer blocks its arrow.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting thick transparent glass vs thin opaque leather.

### OP15g (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `date_thick_glass_vs_thin_wet_paint` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP15a` | parent=`OP15a`)

**Context1:** A printed date lies beneath a thick block of glass.

**Context2:** A printed date lies beneath a thin coat of wet paint.

**Target1:** The date remains easy to read.

**Target2:** The date hides beneath the surface.

Review: 10w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP15a` replacing `sits` with `lies`.

### OP15h (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `coin_deep_water_vs_thin_popcorn_kernels` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP15b` | parent=`OP15b`)

**Context1:** A silver coin rests under a deep pool of water.

**Context2:** A silver coin rests under a thin layer of popcorn kernels.

**Target1:** The coin does not vanish below.

**Target2:** The coin does not stay visible.

Review: 10w / 11w; 6w / 6w. Matched negated-target twin of `OP15b` with zero negation words in either context.

### OP15i (skill=`optical_properties_dissociation` | sub=`thick_or_deep_clear_vs_thin_opaque_layers` | `headlights_thick_plexiglass_vs_thin_foil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP15c` | parent=`OP15c`)

**Context1:** Headlights struck a thick pane of plexiglass at the tollbooth.

**Context2:** Headlights struck a thin sheet of aluminum foil at the tollbooth.

**Target1:** Bright rays traveled straight past.

**Target2:** The barrier halted the beam.

Review: 10w / 11w; 5w / 5w. Matched past-tense twin of `OP15c`.

### OP16a (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `screen_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`OP16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`OP16b`)

**Context1:** Before two lit lamps, the left screen is bright glass and the right screen is dull cardboard.

**Context2:** Before two lit lamps, the right screen is bright glass and the left screen is dull cardboard.

**Target1:** The left screen lets light through.

**Target2:** The right screen lets light through.

Review: 17w / 17w; 6w / 6w. Grid `OP16` aligned cell (`bright` aligns with transmitting, `dull` with blocking), correct entity first; parent for `OP16g`.

### OP16b (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `screen_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance` | grid=`OP16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`OP16a`)

**Context1:** Before two lit lamps, the left screen is dull tissue paper and the right screen is shiny aluminum foil.

**Context2:** Before two lit lamps, the right screen is dull tissue paper and the left screen is shiny aluminum foil.

**Target1:** The left screen lets light through.

**Target2:** The right screen lets light through.

Review: 19w / 19w; 6w / 6w. Grid `OP16` conflicting cell (`dull` conflicts with transmitting, `shiny` with blocking), correct entity first; parent for `OP16h`.

### OP16c (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `work_bulb_dull_wax_paper_vs_shiny_steel` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A work bulb burns behind a dull sheet of wax paper.

**Context2:** A work bulb burns behind a shiny sheet of steel.

**Target1:** Soft glow reaches the outer side.

**Target2:** Darkness covers the outer side.

Review: 11w / 10w; 6w / 5w. Shine-vs-transmission dissociation contrasting dull wax paper vs shiny opaque steel; parent for `OP16i`.

### OP16d (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `hall_lamp_dull_frosted_glass_vs_shiny_brass` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A hallway lamp shines behind a dull panel of frosted glass.

**Context2:** A hallway lamp shines behind a shiny panel of brass.

**Target1:** Pale brightness spreads past the panel.

**Target2:** The panel traps the lamp glow.

Review: 11w / 10w; 6w / 6w. Shine-vs-transmission dissociation contrasting dull frosted glass vs shiny opaque brass.

### OP16e (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `porch_bulb_dull_paper_towel_vs_shiny_copper` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A porch bulb glows behind a dull square of paper towel.

**Context2:** A porch bulb glows behind a shiny square of copper.

**Target1:** Dim light leaks outward.

**Target2:** The square blocks every ray.

Review: 11w / 10w; 4w / 5w. Shine-vs-transmission dissociation contrasting dull paper towel vs shiny opaque copper.

### OP16f (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `lanterns_dull_cotton_vs_shiny_foil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Wrapping two lit lanterns, the front cover is dull cotton cloth and the back cover is shiny aluminum foil.

**Context2:** Wrapping two lit lanterns, the back cover is dull cotton cloth and the front cover is shiny aluminum foil.

**Target1:** The back cover casts deep shade.

**Target2:** The front cover casts deep shade.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting dull translucent cotton cloth vs shiny opaque aluminum foil; parent for converse `OP16j`.

### OP16g (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `screen_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`OP16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`OP16a` | parent=`OP16a`)

**Context1:** Before two lit lamps, the right screen is dull cardboard and the left screen is bright glass.

**Context2:** Before two lit lamps, the left screen is dull cardboard and the right screen is bright glass.

**Target1:** The left screen lets light through.

**Target2:** The right screen lets light through.

Review: 17w / 17w; 6w / 6w. Grid `OP16` aligned mention-order twin of `OP16a`, preserving every word while naming bright glass second.

### OP16h (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `screen_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`OP16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`OP16b` | parent=`OP16b`)

**Context1:** Before two lit lamps, the right screen is shiny aluminum foil and the left screen is dull tissue paper.

**Context2:** Before two lit lamps, the left screen is shiny aluminum foil and the right screen is dull tissue paper.

**Target1:** The left screen lets light through.

**Target2:** The right screen lets light through.

Review: 19w / 19w; 6w / 6w. Grid `OP16` conflicting mention-order twin of `OP16b`, preserving every word while naming dull tissue paper second.

### OP16i (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `work_bulb_dull_wax_paper_vs_shiny_steel` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`OP16c` | parent=`OP16c`)

**Context1:** A work bulb burns behind a dull sheet of wax paper.

**Context2:** A work bulb burns behind a shiny sheet of steel.

**Target1:** Faint light passes through the sheet.

**Target2:** The sheet stops all light inside.

Review: 11w / 10w; 6w / 6w. Matched target-synonym twin of `OP16c` holding contexts fixed.

### OP16j (skill=`optical_properties_dissociation` | sub=`shiny_and_reflective_vs_see_through` | `lanterns_dull_cotton_vs_shiny_foil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`OP16f` | parent=`OP16f`)

**Context1:** Wrapping two lit lanterns, the front cover is dull cotton cloth and the back cover is shiny aluminum foil.

**Context2:** Wrapping two lit lanterns, the back cover is dull cotton cloth and the front cover is shiny aluminum foil.

**Target1:** The front cover glows softly outside.

**Target2:** The back cover glows softly outside.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `OP16f` querying which cover glows outside.
