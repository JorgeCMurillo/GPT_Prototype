# Optical properties family draft — v0.1 (150 pairs: 96 core + 54 matched controls; 2 grids)

Unscored design draft for `optical_properties`, Family 5 of 5 planned families in the `material_properties_pilot` domain (`states_of_matter_and_compressibility`, `permeability_filtration_and_containment`, `deformability_and_fracture`, `hardness_and_surface_resistance`, `optical_properties`).

- **Weighting:** `domain (material_properties) -> family (optical_properties) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **solid transparency, translucency, and opacity; liquid, gas, and airborne aerosol visibility; surface reflection, gloss, and matte finish; and optical cue dissociations** across everyday materials from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No optical cue leakage in contexts** — never label a material `"clear"`, `"transparent"`, `"translucent"`, or `"opaque"` when that property is what is being tested.
  - **No ray-tracing geometry, lens magnification math, or mirror left-right inversion puzzles** — stick to everyday constitutive optical properties of materials.
  - **No permeability/seepage or mechanical fracture tests** → covered in Families 2–3.
- **Scene minimalism & length caps:** Default to **1 material/object + 1 light source or viewer/target** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"` or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `solid_transparency_translucency_and_opacity` | `seeing_details_through_transparent_vs_opaque_solids`, `translucent_glow_and_blurring`, `light_beams_and_cast_shadows`, `reverse_solid_opacity_diagnosis` | Drafted | `OP01a–OP04i` | 37 (24 core + 13 ctrl) |
| `liquid_gas_and_aerosol_visibility` | `seeing_submerged_objects_in_liquids`, `light_beams_and_coatings_with_liquids`, `invisible_gases_vs_visible_clouds_and_aerosols`, `reverse_fluid_and_aerosol_visibility_diagnosis` | Drafted | `OP05a–OP08i` | 37 (24 core + 13 ctrl) |
| `surface_reflection_gloss_and_matte_finish` | `mirror_like_reflections_vs_diffuse_surfaces`, `sunlight_glare_and_specular_flash`, `wet_and_oily_sheen_vs_dry_matte_surfaces`, `reverse_reflection_and_matte_diagnosis` | Drafted | `OP09a–OP12i` | 37 (24 core + 13 ctrl) |
| `optical_properties_dissociation` | `solid_or_heavy_cue_vs_transparency`, `pale_and_tinted_color_vs_opacity`, `thick_or_deep_clear_vs_thin_opaque_layers`, `shiny_and_reflective_vs_see_through` | Drafted | `OP13a–OP16j` | 39 (24 core + 15 ctrl; 2 grids) |
| **Total** | **16 sub-scenarios drafted** | **Drafted** | **`OP01a–OP16j`** | **150 (96 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (52 base + 2 grid-supplement = 54 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (8 base + 2 grid supplement):** `OP01f↔OP01g`, `OP04f↔OP04g`, `OP05f↔OP05g`, `OP08f↔OP08g`, `OP09f↔OP09g`, `OP12f↔OP12g`, `OP13a↔OP13g`, `OP13b↔OP13h`, `OP16a↔OP16g` *(supplement)*, `OP16b↔OP16h` *(supplement)*
- **`context_voice=passive` (4):** `OP01a↔OP01h`, `OP05a↔OP05h`, `OP09a↔OP09h`, `OP13c↔OP13i`
- **`synonym_predicate` (8):** `OP02a↔OP02g`, `OP03a↔OP03g`, `OP06a↔OP06g`, `OP07a↔OP07g`, `OP10a↔OP10g`, `OP11a↔OP11g`, `OP13d↔OP13j`, `OP15a↔OP15g`
- **`target_synonym` (8):** `OP01b↔OP01i`, `OP04a↔OP04h`, `OP05b↔OP05i`, `OP08a↔OP08h`, `OP09b↔OP09i`, `OP12a↔OP12h`, `OP14a↔OP14g`, `OP16c↔OP16i`
- **`target_form=negated` (8, zero context negation):** `OP02b↔OP02h`, `OP03b↔OP03h`, `OP06b↔OP06h`, `OP07b↔OP07h`, `OP10b↔OP10h`, `OP11b↔OP11h`, `OP14b↔OP14h`, `OP15b↔OP15h`
- **`target_polarity=converse` (8):** `OP02f↔OP02i`, `OP03f↔OP03j`, `OP06f↔OP06i`, `OP07f↔OP07j`, `OP10f↔OP10i`, `OP11f↔OP11j`, `OP14f↔OP14i`, `OP16f↔OP16j`
- **`tense=past` (8):** `OP03c↔OP03i`, `OP04b↔OP04i`, `OP07c↔OP07i`, `OP08b↔OP08i`, `OP11c↔OP11i`, `OP12b↔OP12i`, `OP14c↔OP14j`, `OP15c↔OP15i`
- **Strict 2×2 dissociation grids (2):** `OP13` (`OP13a/b/g/h`, `cue_alignment × mention_order`), `OP16` (`OP16a/b/g/h`, `cue_alignment × mention_order`)

---

## Skill 1: `solid_transparency_translucency_and_opacity` (`OP01a–OP04i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests how solids transmit or block light—whether sharp details stay visible behind transparent solids (`glass`, `plastic wrap`, `plexiglass`), whether translucent solids (`tissue paper`, `wax paper`, `frosted glass`, `soft wax`, `paper towel`, `paper`) pass a soft glow while blurring shapes, whether opaque solids cast dark shadows, and reverse diagnosis from observed visibility or shadow outcomes.*

### Sub-scenario 1.1: `seeing_details_through_transparent_vs_opaque_solids` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Objects and printed text remain sharply visible behind transparent solids (`plastic wrap`, `glass`, `plexiglass`), whereas opaque solids (`aluminum foil`, `oak wood`, `steel`, `canvas`, `cardboard`, `ceramic`) hide them from sight.*

### OP01a (`seeing_details_through_transparent_vs_opaque_solids` | `fruit_bowl_plastic_wrap_vs_foil` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nina seals a bowl of fruit under plastic wrap.
- **C2:** Nina seals a bowl of fruit under aluminum foil.
- **T1:** The fruit stays visible inside.
- **T2:** The fruit vanishes from sight.
- **Notes:** 9w / 9w; 5w / 5w. Household wrap baseline contrasting see-through plastic wrap vs opaque aluminum foil; parent for passive `OP01h`.

### OP01b (`seeing_details_through_transparent_vs_opaque_solids` | `diagram_glass_vs_oak_door` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A printed diagram sits behind a shut door of glass.
- **C2:** A printed diagram sits behind a shut door of oak wood.
- **T1:** The diagram remains easy to read.
- **T2:** The diagram hides behind the door.
- **Notes:** 10w / 11w; 6w / 6w. Workshop cabinet baseline contrasting transparent glass vs opaque oak wood door; parent for `OP01i`.

### OP01c (`seeing_details_through_transparent_vs_opaque_solids` | `schedule_plexiglass_vs_steel_case` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A train schedule rests inside a locked case of plexiglass.
- **C2:** A train schedule rests inside a locked case of steel.
- **T1:** The case reveals the schedule.
- **T2:** The case conceals the schedule.
- **Notes:** 10w / 10w; 5w / 5w. Station display case contrast between transparent plexiglass vs opaque steel.

### OP01d (`seeing_details_through_transparent_vs_opaque_solids` | `beetle_jar_plastic_wrap_vs_canvas` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Toby ties plastic wrap across a jar holding beetles.
- **C2:** Toby ties canvas across a jar holding beetles.
- **T1:** The beetles show through the top.
- **T2:** The top screens out the beetles.
- **Notes:** 9w / 8w; 6w / 6w. Field jar contrast between see-through plastic wrap vs opaque canvas cover.

### OP01e (`seeing_details_through_transparent_vs_opaque_solids` | `trophy_box_plexiglass_vs_cardboard` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A trophy stands inside a display box with a plexiglass front.
- **C2:** A trophy stands inside a display box with a cardboard front.
- **T1:** Passersby glimpse the trophy inside.
- **T2:** Passersby miss the trophy completely.
- **Notes:** 11w / 11w; 5w / 5w. Display-box visibility contrast between plexiglass vs cardboard front.

### OP01f (`seeing_details_through_transparent_vs_opaque_solids` | `spice_lids_glass_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Capping two spice jars, the left lid is glass and the right lid is ceramic.
- **C2:** Capping two spice jars, the right lid is glass and the left lid is ceramic.
- **T1:** The left lid exposes the spices.
- **T2:** The right lid exposes the spices.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting transparent glass vs opaque ceramic jar lids; parent for `OP01g`.

### OP01g (`seeing_details_through_transparent_vs_opaque_solids` | `spice_lids_glass_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=OP01f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Capping two spice jars, the right lid is ceramic and the left lid is glass.
- **C2:** Capping two spice jars, the left lid is ceramic and the right lid is glass.
- **T1:** The left lid exposes the spices.
- **T2:** The right lid exposes the spices.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `OP01f`, preserving every word while naming ceramic first.

### OP01h (`seeing_details_through_transparent_vs_opaque_solids` | `fruit_bowl_plastic_wrap_vs_foil` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=OP01a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A bowl of fruit is sealed under plastic wrap by Nina.
- **C2:** A bowl of fruit is sealed under aluminum foil by Nina.
- **T1:** The fruit stays visible inside.
- **T2:** The fruit vanishes from sight.
- **Notes:** 11w / 11w; 5w / 5w. Matched passive-voice twin of `OP01a` holding targets fixed.

### OP01i (`seeing_details_through_transparent_vs_opaque_solids` | `diagram_glass_vs_oak_door` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=OP01b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A printed diagram sits behind a shut door of glass.
- **C2:** A printed diagram sits behind a shut door of oak wood.
- **T1:** The diagram shows plainly inside.
- **T2:** The diagram disappears behind the door.
- **Notes:** 10w / 11w; 5w / 6w. Matched target-synonym twin of `OP01b` holding contexts fixed.

---

### Sub-scenario 1.2: `translucent_glow_and_blurring` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Translucent solids (`tissue paper`, `wax paper`, `frosted glass`, `soft wax`, `paper towel`) let a diffused glow pass through (unlike opaque `cardboard`, `slate`, `rubber`, `copper`) while blurring distant details (unlike transparent `plastic wrap`, `glass`).*

### OP02a (`translucent_glow_and_blurring` | `flashlight_tissue_paper_vs_cardboard` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen tapes a single sheet of tissue paper across a lit flashlight.
- **C2:** Owen tapes a single sheet of cardboard across a lit flashlight.
- **T1:** Soft glow leaks through the sheet.
- **T2:** The sheet traps all light inside.
- **Notes:** 12w / 11w; 6w / 6w. Household flashlight baseline contrasting translucent tissue paper vs opaque cardboard; parent for `OP02g`.

### OP02b (`translucent_glow_and_blurring` | `street_sign_plastic_wrap_vs_wax_paper` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Hana views a distant street sign through a sheet of plastic wrap.
- **C2:** Hana views a distant street sign through a sheet of wax paper.
- **T1:** The letters stay crisp and sharp.
- **T2:** The letters blur into hazy shapes.
- **Notes:** 12w / 12w; 6w / 6w. Distant sign contrast between transparent plastic wrap vs diffusing wax paper; zero context negation, parent for `OP02h`.

### OP02c (`translucent_glow_and_blurring` | `clock_glass_vs_frosted_glass` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Mila peers at a wall clock through a pane of glass.
- **C2:** Mila peers at a wall clock through a pane of frosted glass.
- **T1:** The clock hands appear distinct.
- **T2:** The clock hands smear into haze.
- **Notes:** 11w / 12w; 5w / 6w. Detail-resolution contrast between transparent glass vs translucent frosted glass.

### OP02d (`translucent_glow_and_blurring` | `lantern_soft_wax_vs_slate` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A camp lantern shines behind a thin wall of soft wax.
- **C2:** A camp lantern shines behind a thin wall of slate.
- **T1:** Warm brightness diffuses outward.
- **T2:** Darkness covers the outer face.
- **Notes:** 11w / 10w; 4w / 5w. Outdoor lantern contrast between glowing translucent soft wax vs opaque slate.

### OP02e (`translucent_glow_and_blurring` | `porch_lamp_paper_towel_vs_rubber` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Leo raises a square of paper towel before a bright porch lamp.
- **C2:** Leo raises a square of rubber before a bright porch lamp.
- **T1:** Pale light passes dimly through.
- **T2:** The square stops every ray.
- **Notes:** 12w / 11w; 5w / 5w. Diffused-light contrast between translucent paper towel vs opaque rubber.

### OP02f (`translucent_glow_and_blurring` | `lamp_shades_frosted_glass_vs_copper_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Covering two lit lamps, the left shade is frosted glass and the right shade is copper.
- **C2:** Covering two lit lamps, the right shade is frosted glass and the left shade is copper.
- **T1:** The left shade glows warmly.
- **T2:** The right shade glows warmly.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting translucent frosted glass vs opaque copper shades; parent for converse `OP02i`.

### OP02g (`translucent_glow_and_blurring` | `flashlight_tissue_paper_vs_cardboard` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=OP02a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen fastens a single sheet of tissue paper across a lit flashlight.
- **C2:** Owen fastens a single sheet of cardboard across a lit flashlight.
- **T1:** Soft glow leaks through the sheet.
- **T2:** The sheet traps all light inside.
- **Notes:** 12w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP02a` replacing `tapes` with `fastens`.

### OP02h (`translucent_glow_and_blurring` | `street_sign_plastic_wrap_vs_wax_paper` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=OP02b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Hana views a distant street sign through a sheet of plastic wrap.
- **C2:** Hana views a distant street sign through a sheet of wax paper.
- **T1:** The letters do not blur out.
- **T2:** The letters do not stay sharp.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `OP02b` with zero negation words in either context.

### OP02i (`translucent_glow_and_blurring` | `lamp_shades_frosted_glass_vs_copper_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=OP02f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Covering two lit lamps, the left shade is frosted glass and the right shade is copper.
- **C2:** Covering two lit lamps, the right shade is frosted glass and the left shade is copper.
- **T1:** The right shade stays dark.
- **T2:** The left shade stays dark.
- **Notes:** 16w / 16w; 5w / 5w. Matched converse-polarity twin of `OP02f` querying which shade stays dark.

---

### Sub-scenario 1.3: `light_beams_and_cast_shadows` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Direct beams from sunlight, headlights, or flashlights pass through transparent barriers (`glass`, `plexiglass`, `plastic wrap`), whereas opaque barriers (`slate`, `vinyl tarp`, `felt`, `brick`, `iron`, `leather`) stop the beam and cast dark shade behind.*

### OP03a (`light_beams_and_cast_shadows` | `flashlight_beam_glass_vs_slate` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ravi props a square of glass upright inside a flashlight beam.
- **C2:** Ravi props a square of slate upright inside a flashlight beam.
- **T1:** Bright light reaches the wall behind.
- **T2:** Dark shade falls behind the square.
- **Notes:** 11w / 11w; 6w / 6w. Beam-passage baseline contrasting transparent glass vs opaque slate; parent for `OP03g`.

### OP03b (`light_beams_and_cast_shadows` | `roof_panel_plexiglass_vs_vinyl_tarp` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Direct noon sunlight strikes a roof panel of plexiglass.
- **C2:** Direct noon sunlight strikes a roof panel of vinyl tarp.
- **T1:** Sunbeams travel straight onto the floor.
- **T2:** The panel throws deep shade below.
- **Notes:** 9w / 10w; 6w / 6w. Skylight shadow contrast between plexiglass vs opaque vinyl tarp; zero context negation, parent for `OP03h`.

### OP03c (`light_beams_and_cast_shadows` | `hanging_disc_glass_vs_felt` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sonia aims a flashlight straight at a hanging disc of glass.
- **C2:** Sonia aims a flashlight straight at a hanging disc of felt.
- **T1:** The beam continues onto the fence.
- **T2:** The disc halts the beam cold.
- **Notes:** 11w / 11w; 6w / 6w. Flashlight beam contrast between glass vs opaque felt; parent for past-tense `OP03i`.

### OP03d (`light_beams_and_cast_shadows` | `headlights_plexiglass_vs_brick_barrier` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Headlights shine directly onto a barrier of plexiglass.
- **C2:** Headlights shine directly onto a barrier of brick.
- **T1:** Glare streams past the barrier.
- **T2:** The barrier leaves darkness behind.
- **Notes:** 8w / 8w; 5w / 5w. Streetlight/headlight contrast between transparent plexiglass vs opaque brick barrier.

### OP03e (`light_beams_and_cast_shadows` | `cabinet_shelf_glass_vs_iron` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Morning sunlight enters a cabinet with a glass shelf.
- **C2:** Morning sunlight enters a cabinet with an iron shelf.
- **T1:** Sunlight brightens the space below.
- **T2:** The shelf shadows the space below.
- **Notes:** 9w / 9w; 5w / 6w. Household shelf contrast between light-passing glass vs shadow-casting iron.

### OP03f (`light_beams_and_cast_shadows` | `curtains_plastic_wrap_vs_leather_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Hung in direct sunlight, the left curtain is plastic wrap and the right curtain is leather.
- **C2:** Hung in direct sunlight, the right curtain is plastic wrap and the left curtain is leather.
- **T1:** The right curtain casts a dark shadow.
- **T2:** The left curtain casts a dark shadow.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting plastic wrap vs leather curtains; parent for converse `OP03j`.

### OP03g (`light_beams_and_cast_shadows` | `flashlight_beam_glass_vs_slate` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=OP03a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ravi sets a square of glass upright inside a flashlight beam.
- **C2:** Ravi sets a square of slate upright inside a flashlight beam.
- **T1:** Bright light reaches the wall behind.
- **T2:** Dark shade falls behind the square.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP03a` replacing `props` with `sets`.

### OP03h (`light_beams_and_cast_shadows` | `roof_panel_plexiglass_vs_vinyl_tarp` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=OP03b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Direct noon sunlight strikes a roof panel of plexiglass.
- **C2:** Direct noon sunlight strikes a roof panel of vinyl tarp.
- **T1:** The panel does not shade the floor.
- **T2:** Sunbeams do not cross the panel.
- **Notes:** 9w / 10w; 7w / 6w. Matched negated-target twin of `OP03b` with zero negation words in either context.

### OP03i (`light_beams_and_cast_shadows` | `hanging_disc_glass_vs_felt` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=OP03c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sonia aimed a flashlight straight at a hanging disc of glass.
- **C2:** Sonia aimed a flashlight straight at a hanging disc of felt.
- **T1:** The beam continued onto the fence.
- **T2:** The disc halted the beam cold.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense twin of `OP03c`.

### OP03j (`light_beams_and_cast_shadows` | `curtains_plastic_wrap_vs_leather_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=OP03f` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Hung in direct sunlight, the left curtain is plastic wrap and the right curtain is leather.
- **C2:** Hung in direct sunlight, the right curtain is plastic wrap and the left curtain is leather.
- **T1:** The left curtain admits direct sunlight.
- **T2:** The right curtain admits direct sunlight.
- **Notes:** 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP03f` querying which curtain admits sunlight.

---

### Sub-scenario 1.4: `reverse_solid_opacity_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether sunlight fills a box, whether a bulb glows softly through a wrap, whether signs stay sharp or blur, or which screen glows diagnoses either the hidden solid (`glass` vs `oak wood`, `wax paper` vs `aluminum foil`, `plexiglass` vs `frosted glass`, `paper` vs `leather`) or its optical transmission property.*

### OP04a (`reverse_solid_opacity_diagnosis` | `patio_lid_glass_vs_oak_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Set over a sunny patio box, a lid lets bright sunlight fill the inside.
- **C2:** Set over a sunny patio box, a lid plunges the whole inside into darkness.
- **T1:** The lid consists of glass.
- **T2:** The lid consists of oak wood.
- **Notes:** 14w / 14w; 5w / 6w. Reverse material diagnosis from sunlit interior vs total darkness; parent for `OP04h`.

### OP04b (`reverse_solid_opacity_diagnosis` | `bulb_wrap_wax_paper_vs_foil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Wrapped over a lit bulb, a sheet glows softly while hiding the bulb outline.
- **C2:** Wrapped over a lit bulb, a sheet keeps the outside face completely dark.
- **T1:** The sheet is wax paper.
- **T2:** The sheet is aluminum foil.
- **Notes:** 14w / 13w; 5w / 5w. Reverse translucency vs opacity diagnosis contrasting wax paper vs aluminum foil; parent for past-tense `OP04i`.

### OP04c (`reverse_solid_opacity_diagnosis` | `hall_window_plexiglass_vs_frosted_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Viewed from across the hall, a window shows every street sign sharply.
- **C2:** Viewed from across the hall, a window glows bright while blurring every sign.
- **T1:** The window uses plexiglass.
- **T2:** The window uses frosted glass.
- **Notes:** 12w / 13w; 4w / 5w. Reverse transparent vs translucent diagnosis contrasting plexiglass vs frosted glass.

### OP04d (`reverse_solid_opacity_diagnosis` | `work_lamp_paper_vs_leather_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Held before a work lamp, a sheet lets a faint glow shine through.
- **C2:** Held before a work lamp, a sheet stops every ray and casts deep shade.
- **T1:** Paper forms the sheet.
- **T2:** Leather forms the sheet.
- **Notes:** 13w / 14w; 4w / 4w. Reverse workshop diagnosis contrasting translucent paper vs opaque leather.

### OP04e (`reverse_solid_opacity_diagnosis` | `printed_page_cover_transmission_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=nature`)
- **C1:** Resting above a printed page, a thin cover lets every word read sharply.
- **C2:** Resting above a printed page, a thin cover hides every word from sight.
- **T1:** The cover transmits sharp images.
- **T2:** The cover blocks all vision.
- **Notes:** 13w / 13w; 5w / 5w. Anonymous-substance reverse diagnosis on transparent vs opaque cover.

### OP04f (`reverse_solid_opacity_diagnosis` | `bulb_screens_glow_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Before a lit bulb, the front screen glows softly while the back screen stays dark.
- **C2:** Before a lit bulb, the back screen glows softly while the front screen stays dark.
- **T1:** The front screen lets light pass.
- **T2:** The back screen lets light pass.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse translucency diagnosis; parent for `OP04g`.

### OP04g (`reverse_solid_opacity_diagnosis` | `bulb_screens_glow_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=OP04f` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Before a lit bulb, the back screen stays dark while the front screen glows softly.
- **C2:** Before a lit bulb, the front screen stays dark while the back screen glows softly.
- **T1:** The front screen lets light pass.
- **T2:** The back screen lets light pass.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `OP04f`, preserving every word while naming the dark screen first.

### OP04h (`reverse_solid_opacity_diagnosis` | `patio_lid_glass_vs_oak_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=OP04a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Set over a sunny patio box, a lid lets bright sunlight fill the inside.
- **C2:** Set over a sunny patio box, a lid plunges the whole inside into darkness.
- **T1:** Glass forms the lid.
- **T2:** Oak wood forms the lid.
- **Notes:** 14w / 14w; 4w / 5w. Matched target-synonym twin of `OP04a` holding contexts fixed.

### OP04i (`reverse_solid_opacity_diagnosis` | `bulb_wrap_wax_paper_vs_foil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=OP04b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Wrapped over a lit bulb, a sheet glowed softly while hiding the bulb outline.
- **C2:** Wrapped over a lit bulb, a sheet kept the outside face completely dark.
- **T1:** The sheet was wax paper.
- **T2:** The sheet was aluminum foil.
- **Notes:** 14w / 13w; 5w / 5w. Matched past-tense twin of `OP04b`.

---

## Skill 2: `liquid_gas_and_aerosol_visibility` (`OP05a–OP08i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests light transmission and visibility through fluid and airborne media—whether submerged objects and light beams pass through transparent liquids (`water`, `vinegar`, `rubbing alcohol`, `apple juice`, `iced tea`, `cranberry juice`, `cooking oil`, `corn syrup`, `honey`) versus opaque liquids (`milk`, `black ink`, `muddy water`, `chocolate milk`, `orange juice`, `black coffee`, `tomato juice`, `wet paint`, `molasses`), whether colorless invisible gases (`air`, `nitrogen`, `oxygen`, `carbon dioxide`) keep distant views crisp compared to visible clouds and aerosols (`fog`, `smoke`, `smog`, `dust cloud`, `mist`, `exhaust`, `ash cloud`), and reverse diagnosis from observed visibility.*

### Sub-scenario 2.1: `seeing_submerged_objects_in_liquids` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Small objects resting on the base of a cup, jar, bucket, or bowl remain visible through transparent liquids (`vinegar`, `rubbing alcohol`, `water`, `iced tea`, `corn syrup`, `apple juice`) while vanishing beneath opaque liquids (`milk`, `black ink`, `muddy water`, `chocolate milk`, `orange juice`, `black coffee`).*

### OP05a (`seeing_submerged_objects_in_liquids` | `coin_jar_vinegar_vs_milk` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli places a coin at the base of a jar of vinegar.
- **C2:** Eli places a coin at the base of a jar of milk.
- **T1:** The coin shows from above.
- **T2:** The coin hides beneath the surface.
- **Notes:** 12w / 12w; 5w / 6w. Household submerged-object baseline contrasting vinegar vs opaque milk; parent for passive `OP05h`.

### OP05b (`seeing_submerged_objects_in_liquids` | `washer_cup_alcohol_vs_black_ink` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A brass washer lies submerged inside a cup of rubbing alcohol.
- **C2:** A brass washer lies submerged inside a cup of black ink.
- **T1:** The washer remains plain to see.
- **T2:** The washer vanishes into darkness.
- **Notes:** 11w / 11w; 6w / 5w. Workshop visibility contrast between rubbing alcohol vs opaque black ink; parent for `OP05i`.

### OP05c (`seeing_submerged_objects_in_liquids` | `pebbles_bucket_water_vs_muddy_water` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Smooth pebbles sit along the floor of a bucket of water.
- **C2:** Smooth pebbles sit along the floor of a bucket of muddy water.
- **T1:** Every pebble appears sharply below.
- **T2:** The liquid obscures every pebble.
- **Notes:** 11w / 12w; 5w / 5w. Outdoor visibility contrast between water vs opaque muddy water.

### OP05d (`seeing_submerged_objects_in_liquids` | `spoon_mug_iced_tea_vs_chocolate_milk` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A metal spoon rests deep inside a mug of iced tea.
- **C2:** A metal spoon rests deep inside a mug of chocolate milk.
- **T1:** The spoon outline stays visible.
- **T2:** The spoon fades out of sight.
- **Notes:** 11w / 11w; 5w / 6w. Submerged visibility contrast between tinted transparent iced tea vs opaque chocolate milk.

### OP05e (`seeing_submerged_objects_in_liquids` | `marble_bottle_corn_syrup_vs_orange_juice` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A marble sinks to the base of a bottle holding corn syrup.
- **C2:** A marble sinks to the base of a bottle holding orange juice.
- **T1:** The liquid reveals the marble.
- **T2:** The liquid conceals the marble.
- **Notes:** 12w / 12w; 5w / 5w. Bottle visibility contrast between transparent corn syrup vs opaque orange juice.

### OP05f (`seeing_submerged_objects_in_liquids` | `rings_bowls_apple_juice_vs_black_coffee_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Submerging two rings, the left bowl holds apple juice and the right bowl holds black coffee.
- **C2:** Submerging two rings, the right bowl holds apple juice and the left bowl holds black coffee.
- **T1:** The left bowl exposes its ring.
- **T2:** The right bowl exposes its ring.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting apple juice vs opaque black coffee; parent for `OP05g`.

### OP05g (`seeing_submerged_objects_in_liquids` | `rings_bowls_apple_juice_vs_black_coffee_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=OP05f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Submerging two rings, the right bowl holds black coffee and the left bowl holds apple juice.
- **C2:** Submerging two rings, the left bowl holds black coffee and the right bowl holds apple juice.
- **T1:** The left bowl exposes its ring.
- **T2:** The right bowl exposes its ring.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `OP05f`, preserving every word while naming black coffee first.

### OP05h (`seeing_submerged_objects_in_liquids` | `coin_jar_vinegar_vs_milk` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=OP05a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A coin is placed at the base of a jar of vinegar by Eli.
- **C2:** A coin is placed at the base of a jar of milk by Eli.
- **T1:** The coin shows from above.
- **T2:** The coin hides beneath the surface.
- **Notes:** 14w / 14w; 5w / 6w. Matched passive-voice twin of `OP05a` holding targets fixed.

### OP05i (`seeing_submerged_objects_in_liquids` | `washer_cup_alcohol_vs_black_ink` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=OP05b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A brass washer lies submerged inside a cup of rubbing alcohol.
- **C2:** A brass washer lies submerged inside a cup of black ink.
- **T1:** The washer stays visible inside.
- **T2:** The washer disappears from sight.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym twin of `OP05b` holding contexts fixed.

---

### Sub-scenario 2.2: `light_beams_and_coatings_with_liquids` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Light beams and underlying surface markings pass through transparent liquids (`apple juice`, `cooking oil`, `cranberry juice`, `water`, `honey`, `vinegar`), whereas opaque liquids (`tomato juice`, `wet paint`, `molasses`, `black ink`, `milk`, `chocolate milk`) stop beams or cover markings.*

### OP06a (`light_beams_and_coatings_with_liquids` | `flashlight_pitcher_apple_vs_tomato_juice` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Devon aims a flashlight through a glass pitcher of apple juice.
- **C2:** Devon aims a flashlight through a glass pitcher of tomato juice.
- **T1:** Bright light crosses out the far side.
- **T2:** The pitcher traps the beam inside.
- **Notes:** 11w / 11w; 7w / 6w. Household light-beam contrast between apple juice vs opaque tomato juice; parent for `OP06g`.

### OP06b (`light_beams_and_coatings_with_liquids` | `coat_chalked_arrow_oil_vs_wet_paint` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Nora brushes a coat of cooking oil across a chalked arrow.
- **C2:** Nora brushes a coat of wet paint across a chalked arrow.
- **T1:** The arrow stays legible beneath.
- **T2:** The coat covers the arrow completely.
- **Notes:** 11w / 11w; 5w / 6w. Workshop coating contrast between transparent cooking oil vs opaque wet paint; zero context negation, parent for `OP06h`.

### OP06c (`light_beams_and_coatings_with_liquids` | `sunlight_bottle_cranberry_vs_molasses` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Morning sunlight strikes a glass bottle brimming with cranberry juice.
- **C2:** Morning sunlight strikes a glass bottle brimming with molasses.
- **T1:** Filtered light reaches the counter behind.
- **T2:** Dark shade falls behind the bottle.
- **Notes:** 10w / 9w; 6w / 6w. Sunlight transmission contrast between cranberry juice vs opaque molasses.

### OP06d (`light_beams_and_coatings_with_liquids` | `film_number_water_vs_black_ink` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kira spreads a film of water over a printed number.
- **C2:** Kira spreads a film of black ink over a printed number.
- **T1:** The number remains easy to read.
- **T2:** The film blots out the number.
- **Notes:** 10w / 11w; 6w / 6w. Surface-film contrast between transparent water vs opaque black ink.

### OP06e (`light_beams_and_coatings_with_liquids` | `lantern_jar_honey_vs_milk` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Camp lantern rays strike a jar containing honey.
- **C2:** Camp lantern rays strike a jar containing milk.
- **T1:** Warm light passes through the jar.
- **T2:** The jar blocks the rays inside.
- **Notes:** 8w / 8w; 6w / 6w. Camp lantern contrast between translucent/clear golden honey vs opaque milk.

### OP06f (`light_beams_and_coatings_with_liquids` | `flasks_lamp_vinegar_vs_chocolate_milk_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Set before a lamp, the left flask holds vinegar and the right flask holds chocolate milk.
- **C2:** Set before a lamp, the right flask holds vinegar and the left flask holds chocolate milk.
- **T1:** The right flask casts a dark shadow.
- **T2:** The left flask casts a dark shadow.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting vinegar vs opaque chocolate milk flasks; parent for converse `OP06i`.

### OP06g (`light_beams_and_coatings_with_liquids` | `flashlight_pitcher_apple_vs_tomato_juice` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=OP06a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Devon points a flashlight through a glass pitcher of apple juice.
- **C2:** Devon points a flashlight through a glass pitcher of tomato juice.
- **T1:** Bright light crosses out the far side.
- **T2:** The pitcher traps the beam inside.
- **Notes:** 11w / 11w; 7w / 6w. Matched synonym-predicate twin of `OP06a` replacing `aims` with `points`.

### OP06h (`light_beams_and_coatings_with_liquids` | `coat_chalked_arrow_oil_vs_wet_paint` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=OP06b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Nora brushes a coat of cooking oil across a chalked arrow.
- **C2:** Nora brushes a coat of wet paint across a chalked arrow.
- **T1:** The coat does not hide the arrow.
- **T2:** The arrow does not stay legible.
- **Notes:** 11w / 11w; 7w / 6w. Matched negated-target twin of `OP06b` with zero negation words in either context.

### OP06i (`light_beams_and_coatings_with_liquids` | `flasks_lamp_vinegar_vs_chocolate_milk_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=OP06f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Set before a lamp, the left flask holds vinegar and the right flask holds chocolate milk.
- **C2:** Set before a lamp, the right flask holds vinegar and the left flask holds chocolate milk.
- **T1:** The left flask lets rays pass.
- **T2:** The right flask lets rays pass.
- **Notes:** 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP06f` querying which flask lets rays pass.

---

### Sub-scenario 2.3: `invisible_gases_vs_visible_clouds_and_aerosols` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Colorless invisible gases (`air`, `nitrogen`, `carbon dioxide`) keep distant views and lamps crisp, whereas suspended clouds and aerosols (`fog`, `smoke`, `smog`, `dust cloud`, `mist`, `exhaust`) dim, blur, or obscure the view.*

### OP07a (`invisible_gases_vs_visible_clouds_and_aerosols` | `valley_tower_air_vs_fog` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Air hangs across the valley between a hiker and a tower.
- **C2:** Fog hangs across the valley between a hiker and a tower.
- **T1:** The tower outline stays sharp.
- **T2:** The tower fades into haze.
- **Notes:** 11w / 11w; 5w / 5w. Valley visibility baseline contrasting invisible air vs visible fog; parent for `OP07g`.

### OP07b (`invisible_gases_vs_visible_clouds_and_aerosols` | `tank_lantern_nitrogen_vs_smoke` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Inside a sealed glass tank, nitrogen surrounds a glowing lantern.
- **C2:** Inside a sealed glass tank, smoke surrounds a glowing lantern.
- **T1:** The lantern appears crisp inside.
- **T2:** A murky veil dims the lantern.
- **Notes:** 10w / 10w; 5w / 6w. Enclosed visibility contrast between invisible nitrogen vs smoky aerosol; zero context negation, parent for `OP07h`.

### OP07c (`invisible_gases_vs_visible_clouds_and_aerosols` | `highway_skyline_air_vs_smog` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Air settles over the highway in front of the skyline.
- **C2:** Smog settles over the highway in front of the skyline.
- **T1:** Distant buildings stand out sharply.
- **T2:** Haze dulls the distant buildings.
- **Notes:** 10w / 10w; 5w / 5w. Highway visibility contrast between air vs smog; parent for past-tense `OP07i`.

### OP07d (`invisible_gases_vs_visible_clouds_and_aerosols` | `track_sign_air_vs_dust_cloud` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A pocket of air drifts across the track ahead of the finish sign.
- **C2:** A dust cloud drifts across the track ahead of the finish sign.
- **T1:** Runners read the finish sign.
- **T2:** Runners lose sight of the sign.
- **Notes:** 13w / 12w; 5w / 6w. Track visibility contrast between invisible air vs suspended dust cloud.

### OP07e (`invisible_gases_vs_visible_clouds_and_aerosols` | `dock_buoy_air_vs_mist` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A gust of air sweeps between the dock and a buoy.
- **C2:** A bank of mist sweeps between the dock and a buoy.
- **T1:** The buoy remains plain to spot.
- **T2:** The buoy softens into a blur.
- **Notes:** 11w / 11w; 6w / 6w. Waterfront visibility contrast between air vs visible mist.

### OP07f (`invisible_gases_vs_visible_clouds_and_aerosols` | `boxes_carbon_dioxide_vs_exhaust_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Inside two glass boxes, the left box traps carbon dioxide and the right box traps exhaust.
- **C2:** Inside two glass boxes, the right box traps carbon dioxide and the left box traps exhaust.
- **T1:** The right box clouds the view.
- **T2:** The left box clouds the view.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting invisible carbon dioxide vs smoky exhaust; parent for converse `OP07j`.

### OP07g (`invisible_gases_vs_visible_clouds_and_aerosols` | `valley_tower_air_vs_fog` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=OP07a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Air drifts across the valley between a hiker and a tower.
- **C2:** Fog drifts across the valley between a hiker and a tower.
- **T1:** The tower outline stays sharp.
- **T2:** The tower fades into haze.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `OP07a` replacing `hangs` with `drifts`.

### OP07h (`invisible_gases_vs_visible_clouds_and_aerosols` | `tank_lantern_nitrogen_vs_smoke` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=OP07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Inside a sealed glass tank, nitrogen surrounds a glowing lantern.
- **C2:** Inside a sealed glass tank, smoke surrounds a glowing lantern.
- **T1:** The lantern does not dim inside.
- **T2:** The lantern does not appear crisp.
- **Notes:** 10w / 10w; 6w / 6w. Matched negated-target twin of `OP07b` with zero negation words in either context.

### OP07i (`invisible_gases_vs_visible_clouds_and_aerosols` | `highway_skyline_air_vs_smog` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=OP07c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Air settled over the highway in front of the skyline.
- **C2:** Smog settled over the highway in front of the skyline.
- **T1:** Distant buildings stood out sharply.
- **T2:** Haze dulled the distant buildings.
- **Notes:** 10w / 10w; 5w / 5w. Matched past-tense twin of `OP07c`.

### OP07j (`invisible_gases_vs_visible_clouds_and_aerosols` | `boxes_carbon_dioxide_vs_exhaust_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=OP07f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Inside two glass boxes, the left box traps carbon dioxide and the right box traps exhaust.
- **C2:** Inside two glass boxes, the right box traps carbon dioxide and the left box traps exhaust.
- **T1:** The left box keeps a sharp view.
- **T2:** The right box keeps a sharp view.
- **Notes:** 16w / 16w; 7w / 7w. Matched converse-polarity twin of `OP07f` querying which box keeps a sharp view.

---

### Sub-scenario 2.4: `reverse_fluid_and_aerosol_visibility_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether pebbles, stenciled letters, a back bulb, or a flashlight beam show through a liquid or chamber medium diagnoses either the hidden substance (`water` vs `muddy water`, `cooking oil` vs `wet paint`, `oxygen` vs `ash cloud`, `vinegar` vs `black ink`) or its light-transmission property.*

### OP08a (`reverse_fluid_and_aerosol_visibility_diagnosis` | `pool_pebbles_water_vs_muddy_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Looking into a shallow pool, a walker spots every pebble on the bed.
- **C2:** Looking into a shallow pool, a walker misses every pebble on the bed.
- **T1:** The pool holds water.
- **T2:** The pool holds muddy water.
- **Notes:** 13w / 13w; 4w / 5w. Reverse outdoor diagnosis from submerged pebble visibility; parent for `OP08h`.

### OP08b (`reverse_fluid_and_aerosol_visibility_diagnosis` | `sign_coat_oil_vs_wet_paint_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Brushed across a stenciled sign, a liquid coat leaves every letter readable.
- **C2:** Brushed across a stenciled sign, a liquid coat hides every letter beneath.
- **T1:** The coat is cooking oil.
- **T2:** The coat is wet paint.
- **Notes:** 12w / 12w; 5w / 5w. Reverse coating diagnosis contrasting cooking oil vs opaque wet paint; parent for past-tense `OP08i`.

### OP08c (`reverse_fluid_and_aerosol_visibility_diagnosis` | `chamber_bulb_oxygen_vs_ash_cloud_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Inside a sealed chamber, the medium lets a back bulb shine sharply through.
- **C2:** Inside a sealed chamber, the medium hides a back bulb in murky darkness.
- **T1:** The chamber contains oxygen.
- **T2:** The chamber contains an ash cloud.
- **Notes:** 13w / 13w; 4w / 6w. Reverse gas vs aerosol diagnosis contrasting invisible oxygen vs opaque ash cloud.

### OP08d (`reverse_fluid_and_aerosol_visibility_diagnosis` | `jar_dime_vinegar_vs_black_ink_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Poured into a jar over a dime, a liquid leaves the dime visible.
- **C2:** Poured into a jar over a dime, a liquid hides the dime completely.
- **T1:** The liquid consists of vinegar.
- **T2:** The liquid consists of black ink.
- **Notes:** 13w / 13w; 5w / 6w. Reverse liquid diagnosis contrasting transparent vinegar vs opaque black ink.

### OP08e (`reverse_fluid_and_aerosol_visibility_diagnosis` | `vial_beam_transmission_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Shone into a full vial, a flashlight beam exits brightly from the far wall.
- **C2:** Shone into a full vial, a flashlight beam dies inside and casts dark shade.
- **T1:** The liquid transmits light.
- **T2:** The liquid stops light.
- **Notes:** 14w / 14w; 4w / 4w. Anonymous-substance reverse diagnosis inferring liquid light transmission from beam exit vs shadow.

### OP08f (`reverse_fluid_and_aerosol_visibility_diagnosis` | `mugs_keys_opacity_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=household`)
- **C1:** Covering matching keys, the left mug hides its key while the right mug reveals its key.
- **C2:** Covering matching keys, the right mug hides its key while the left mug reveals its key.
- **T1:** The left liquid blocks sight.
- **T2:** The right liquid blocks sight.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) anonymous reverse liquid visibility diagnosis; parent for `OP08g`.

### OP08g (`reverse_fluid_and_aerosol_visibility_diagnosis` | `mugs_keys_opacity_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=OP08f` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=household`)
- **C1:** Covering matching keys, the right mug reveals its key while the left mug hides its key.
- **C2:** Covering matching keys, the left mug reveals its key while the right mug hides its key.
- **T1:** The left liquid blocks sight.
- **T2:** The right liquid blocks sight.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `OP08f`, preserving every word while naming the revealing mug first.

### OP08h (`reverse_fluid_and_aerosol_visibility_diagnosis` | `pool_pebbles_water_vs_muddy_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=OP08a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Looking into a shallow pool, a walker spots every pebble on the bed.
- **C2:** Looking into a shallow pool, a walker misses every pebble on the bed.
- **T1:** Water fills the pool.
- **T2:** Muddy water fills the pool.
- **Notes:** 13w / 13w; 4w / 5w. Matched target-synonym twin of `OP08a` holding contexts fixed.

### OP08i (`reverse_fluid_and_aerosol_visibility_diagnosis` | `sign_coat_oil_vs_wet_paint_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=OP08b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Brushed across a stenciled sign, a liquid coat left every letter readable.
- **C2:** Brushed across a stenciled sign, a liquid coat hid every letter beneath.
- **T1:** The coat was cooking oil.
- **T2:** The coat was wet paint.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense twin of `OP08b`.

---

## Skill 3: `surface_reflection_gloss_and_matte_finish` (`OP09a–OP12i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests how surfaces bounce back light—whether smooth reflective surfaces (still `water`, `aluminum foil`, `steel`, `glass`, `brass`, `plexiglass`, `copper`, `ceramic`) produce mirror-like reflections and bright glare compared to dull matte surfaces (`dry sand`, `felt`, `cardboard`, `brick`, `unglazed clay`, `charcoal`, `burlap`, `pumice`, `chalk`, `cotton cloth`, `oak wood`), whether wet and oily coatings (`wet paint`, `cooking oil`, `honey`, `motor oil`, `maple syrup`) create a glossy sheen compared to dry matte materials (`dry plaster`, `ground cinnamon`, `dry breadcrumbs`, `sawdust`, `flour`, `chalk dust`), and reverse diagnosis from observed reflection or sheen.*

### Sub-scenario 3.1: `mirror_like_reflections_vs_diffuse_surfaces` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Smooth reflective surfaces (still `water`, `aluminum foil`, `steel`, `glass`, `brass`, `plexiglass`) reflect recognizable images of nearby clouds, flames, bulbs, signs, or faces, whereas dull matte surfaces (`dry sand`, `felt`, `cardboard`, `brick`, `unglazed clay`, `charcoal`) stay blank of reflections.*

### OP09a (`mirror_like_reflections_vs_diffuse_surfaces` | `basin_clouds_water_vs_dry_sand` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya views the sky over a wide basin of still water.
- **C2:** Maya views the sky over a wide basin of dry sand.
- **T1:** The basin mirrors the clouds above.
- **T2:** The basin stays blank of reflections.
- **Notes:** 11w / 11w; 6w / 6w. Outdoor reflection baseline contrasting still water vs matte dry sand; parent for passive `OP09h`.

### OP09b (`mirror_like_reflections_vs_diffuse_surfaces` | `candle_sheet_foil_vs_felt` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Sam stands a sheet of aluminum foil beside a lit candle.
- **C2:** Sam stands a sheet of felt beside a lit candle.
- **T1:** The sheet reflects the bright flame.
- **T2:** The sheet shows a plain dull glow.
- **Notes:** 11w / 10w; 6w / 7w. Candle reflection contrast between aluminum foil vs matte felt; parent for `OP09i`.

### OP09c (`mirror_like_reflections_vs_diffuse_surfaces` | `bulb_tray_steel_vs_cardboard` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A hanging bulb burns above a tray of steel.
- **C2:** A hanging bulb burns above a tray of cardboard.
- **T1:** The tray returns a bulb image.
- **T2:** The tray gives back only dull light.
- **Notes:** 9w / 9w; 6w / 7w. Workshop reflection contrast between steel vs matte cardboard tray.

### OP09d (`mirror_like_reflections_vs_diffuse_surfaces` | `neon_sign_wall_glass_vs_brick` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Neon storefront signs glow across from a wall of glass.
- **C2:** Neon storefront signs glow across from a wall of brick.
- **T1:** The wall echoes the glowing letters.
- **T2:** The wall breaks up the letter shapes.
- **Notes:** 10w / 10w; 6w / 7w. Streetfront reflection contrast between smooth glass vs rough brick wall.

### OP09e (`mirror_like_reflections_vs_diffuse_surfaces` | `disc_face_brass_vs_unglazed_clay` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A player glances down at a broad disc of brass.
- **C2:** A player glances down at a broad disc of unglazed clay.
- **T1:** The disc brings back a faint face.
- **T2:** The disc holds a plain dull look.
- **Notes:** 10w / 11w; 7w / 7w. Medal/disc reflection contrast between smooth brass vs matte unglazed clay.

### OP09f (`mirror_like_reflections_vs_diffuse_surfaces` | `tiles_lamp_plexiglass_vs_charcoal_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Beside a desk lamp, the left tile is plexiglass and the right tile is charcoal.
- **C2:** Beside a desk lamp, the right tile is plexiglass and the left tile is charcoal.
- **T1:** The left tile displays the lamp outline.
- **T2:** The right tile displays the lamp outline.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting smooth plexiglass vs matte charcoal; parent for `OP09g`.

### OP09g (`mirror_like_reflections_vs_diffuse_surfaces` | `tiles_lamp_plexiglass_vs_charcoal_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=OP09f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Beside a desk lamp, the right tile is charcoal and the left tile is plexiglass.
- **C2:** Beside a desk lamp, the left tile is charcoal and the right tile is plexiglass.
- **T1:** The left tile displays the lamp outline.
- **T2:** The right tile displays the lamp outline.
- **Notes:** 15w / 15w; 7w / 7w. Strict mention-order twin of `OP09f`, preserving every word while naming charcoal first.

### OP09h (`mirror_like_reflections_vs_diffuse_surfaces` | `basin_clouds_water_vs_dry_sand` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=OP09a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** The sky is viewed over a wide basin of still water by Maya.
- **C2:** The sky is viewed over a wide basin of dry sand by Maya.
- **T1:** The basin mirrors the clouds above.
- **T2:** The basin stays blank of reflections.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice twin of `OP09a` holding targets fixed.

### OP09i (`mirror_like_reflections_vs_diffuse_surfaces` | `candle_sheet_foil_vs_felt` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=OP09b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Sam stands a sheet of aluminum foil beside a lit candle.
- **C2:** Sam stands a sheet of felt beside a lit candle.
- **T1:** The sheet bounces back the flame image.
- **T2:** The sheet spreads out soft plain light.
- **Notes:** 11w / 10w; 7w / 7w. Matched target-synonym twin of `OP09b` holding contexts fixed.

---

### Sub-scenario 3.2: `sunlight_glare_and_specular_flash` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Direct sunlight, headlights, or flashlights hitting smooth metallic, glass, or glazed surfaces (`copper`, `steel`, `ceramic`, `brass`, `aluminum foil`, `glass`) throw sharp glare or reflected light spots, whereas rough or fibrous matte surfaces (`burlap`, `cardboard`, `pumice`, `chalk`, `cotton cloth`, `oak wood`) scatter light softly without harsh glare.*

### OP10a (`sunlight_glare_and_specular_flash` | `bench_sheet_copper_vs_burlap` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Noon sunlight strikes a sheet of copper on a park bench.
- **C2:** Noon sunlight strikes a sheet of burlap on a park bench.
- **T1:** The sheet sends out bright glare.
- **T2:** The sheet stays free of glare.
- **Notes:** 11w / 11w; 6w / 6w. Park sunlight glare baseline contrasting copper vs matte burlap; parent for `OP10g`.

### OP10b (`sunlight_glare_and_specular_flash` | `ceiling_spot_steel_vs_cardboard_lid` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Zoe tilts a steel lid beneath a flashlight toward the ceiling.
- **C2:** Zoe tilts a cardboard lid beneath a flashlight toward the ceiling.
- **T1:** The ceiling lights up overhead.
- **T2:** The ceiling remains dim overhead.
- **Notes:** 11w / 11w; 5w / 5w. Flashlight bounce contrast between steel vs cardboard lid; zero context negation, parent for `OP10h`.

### OP10c (`sunlight_glare_and_specular_flash` | `headlights_ceramic_vs_pumice` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Headlights sweep across a dry square of ceramic by the curb.
- **C2:** Headlights sweep across a dry square of pumice by the curb.
- **T1:** The square bounces a bright flash.
- **T2:** The square scatters soft even light.
- **Notes:** 11w / 11w; 6w / 6w. Curb headlight contrast between smooth glazed ceramic vs rough porous pumice.

### OP10d (`sunlight_glare_and_specular_flash` | `sun_block_brass_vs_chalk` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Late sun shines directly onto a block of brass on the grass.
- **C2:** Late sun shines directly onto a block of chalk on the grass.
- **T1:** The block throws harsh glare outward.
- **T2:** The block keeps a soft finish.
- **Notes:** 12w / 12w; 6w / 6w. Direct sunlight contrast between reflective brass vs matte chalk.

### OP10e (`sunlight_glare_and_specular_flash` | `work_lamp_foil_vs_cotton_cloth` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A work lamp points straight at a panel of aluminum foil.
- **C2:** A work lamp points straight at a panel of cotton cloth.
- **T1:** The panel glares back sharply.
- **T2:** The panel absorbs the harsh glare.
- **Notes:** 11w / 11w; 5w / 6w. Workshop glare contrast between aluminum foil vs matte cotton cloth.

### OP10f (`sunlight_glare_and_specular_flash` | `boards_sun_glass_vs_oak_wood_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Angled in bright sun, the left board is glass and the right board is oak wood.
- **C2:** Angled in bright sun, the right board is glass and the left board is oak wood.
- **T1:** The left board casts a bright beam.
- **T2:** The right board casts a bright beam.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting reflective glass vs matte oak wood boards; parent for converse `OP10i`.

### OP10g (`sunlight_glare_and_specular_flash` | `bench_sheet_copper_vs_burlap` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=OP10a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Noon sunlight hits a sheet of copper on a park bench.
- **C2:** Noon sunlight hits a sheet of burlap on a park bench.
- **T1:** The sheet sends out bright glare.
- **T2:** The sheet stays free of glare.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP10a` replacing `strikes` with `hits`.

### OP10h (`sunlight_glare_and_specular_flash` | `ceiling_spot_steel_vs_cardboard_lid` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=OP10b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Zoe tilts a steel lid beneath a flashlight toward the ceiling.
- **C2:** Zoe tilts a cardboard lid beneath a flashlight toward the ceiling.
- **T1:** The ceiling does not stay dim.
- **T2:** The ceiling does not light up.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `OP10b` with zero negation words in either context.

### OP10i (`sunlight_glare_and_specular_flash` | `boards_sun_glass_vs_oak_wood_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=OP10f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Angled in bright sun, the left board is glass and the right board is oak wood.
- **C2:** Angled in bright sun, the right board is glass and the left board is oak wood.
- **T1:** The right board avoids harsh glare.
- **T2:** The left board avoids harsh glare.
- **Notes:** 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP10f` querying which board avoids glare.

---

### Sub-scenario 3.3: `wet_and_oily_sheen_vs_dry_matte_surfaces` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Wet or oily liquid coatings (`wet paint`, `cooking oil`, `honey`, `motor oil`, `maple syrup`) give a surface a glossy sheen and bright highlights under lamps or sun, whereas dry powdery or porous coatings (`dry plaster`, `ground cinnamon`, `dry breadcrumbs`, `sawdust`, `flour`, `chalk dust`) leave a dull matte look.*

### OP11a (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `wall_patch_wet_paint_vs_dry_plaster` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Overhead light reaches a wall patch coated in wet paint.
- **C2:** Overhead light reaches a wall patch coated in dry plaster.
- **T1:** The patch gleams with bright highlights.
- **T2:** The patch keeps a dull, sheen-free look.
- **Notes:** 10w / 10w; 6w / 7w. Workshop wall sheen baseline contrasting glossy wet paint vs matte dry plaster; parent for `OP11g`.

### OP11b (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `slate_board_oil_vs_ground_cinnamon` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Under a kitchen lamp, Caleb spreads cooking oil across a slate board.
- **C2:** Under a kitchen lamp, Caleb spreads ground cinnamon across a slate board.
- **T1:** The board catches a glossy sheen.
- **T2:** The board takes a soft matte finish.
- **Notes:** 12w / 12w; 6w / 7w. Kitchen sheen contrast between cooking oil vs matte ground cinnamon; zero context negation, parent for `OP11h`.

### OP11c (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `baking_tray_honey_vs_dry_breadcrumbs` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Sunbeams fall across a baking tray coated with honey.
- **C2:** Sunbeams fall across a baking tray coated with dry breadcrumbs.
- **T1:** The tray shines under the sun.
- **T2:** The tray stays dull under the sun.
- **Notes:** 9w / 10w; 6w / 7w. Kitchen sheen contrast between glossy honey vs matte dry breadcrumbs; parent for past-tense `OP11i`.

### OP11d (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `pavement_motor_oil_vs_sawdust` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Streetlights shine down on pavement covered with motor oil.
- **C2:** Streetlights shine down on pavement covered with sawdust.
- **T1:** The pavement glistens under the lamps.
- **T2:** The pavement remains muted and dull.
- **Notes:** 9w / 8w; 6w / 6w. Streetlight sheen contrast between glossy motor oil vs matte sawdust.

### OP11e (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `stone_step_maple_syrup_vs_flour` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Morning light lands on a stone step coated with maple syrup.
- **C2:** Morning light lands on a stone step coated with flour.
- **T1:** The step picks up bright highlights.
- **T2:** The step loses any bright sheen.
- **Notes:** 11w / 10w; 6w / 6w. Outdoor step sheen contrast between glossy maple syrup vs matte flour.

### OP11f (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `tiles_cooking_oil_vs_chalk_dust_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Under shop lights, the left tile holds cooking oil and the right tile holds chalk dust.
- **C2:** Under shop lights, the right tile holds cooking oil and the left tile holds chalk dust.
- **T1:** The left tile displays a slick sheen.
- **T2:** The right tile displays a slick sheen.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting glossy cooking oil vs matte chalk dust; parent for converse `OP11j`.

### OP11g (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `wall_patch_wet_paint_vs_dry_plaster` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=OP11a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Overhead light touches a wall patch coated in wet paint.
- **C2:** Overhead light touches a wall patch coated in dry plaster.
- **T1:** The patch gleams with bright highlights.
- **T2:** The patch keeps a dull, sheen-free look.
- **Notes:** 10w / 10w; 6w / 7w. Matched synonym-predicate twin of `OP11a` replacing `reaches` with `touches`.

### OP11h (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `slate_board_oil_vs_ground_cinnamon` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=OP11b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Under a kitchen lamp, Caleb spreads cooking oil across a slate board.
- **C2:** Under a kitchen lamp, Caleb spreads ground cinnamon across a slate board.
- **T1:** The board does not look matte.
- **T2:** The board does not look glossy.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `OP11b` with zero negation words in either context.

### OP11i (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `baking_tray_honey_vs_dry_breadcrumbs` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=OP11c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Sunbeams fell across a baking tray coated with honey.
- **C2:** Sunbeams fell across a baking tray coated with dry breadcrumbs.
- **T1:** The tray shone under the sun.
- **T2:** The tray stayed dull under the sun.
- **Notes:** 9w / 10w; 6w / 7w. Matched past-tense twin of `OP11c`.

### OP11j (`wet_and_oily_sheen_vs_dry_matte_surfaces` | `tiles_cooking_oil_vs_chalk_dust_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=OP11f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Under shop lights, the left tile holds cooking oil and the right tile holds chalk dust.
- **C2:** Under shop lights, the right tile holds cooking oil and the left tile holds chalk dust.
- **T1:** The right tile looks dry and matte.
- **T2:** The left tile looks dry and matte.
- **Notes:** 16w / 16w; 7w / 7w. Matched converse-polarity twin of `OP11f` querying which tile looks matte.

---

### Sub-scenario 3.4: `reverse_reflection_and_matte_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a tilted square throws a glare spot, whether a wall shows bright highlights, whether a tray mirrors leaves, or which cover reflects a lamp diagnoses either the hidden substance (`steel` vs `felt`, `wet paint` vs `dry plaster`, `water` vs `dry sand`, `brass` vs `chalk`) or glossy vs matte finish.*

### OP12a (`reverse_reflection_and_matte_diagnosis` | `square_glare_steel_vs_felt_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Tilted beneath a flashlight, a square sends a bright glare spot onto the wall.
- **C2:** Tilted beneath a flashlight, a square scatters soft light across its own face.
- **T1:** The square consists of steel.
- **T2:** The square consists of felt.
- **Notes:** 14w / 13w; 5w / 5w. Reverse workshop diagnosis from flashlight glare spot vs diffuse light; parent for `OP12h`.

### OP12b (`reverse_reflection_and_matte_diagnosis` | `wall_sheen_wet_paint_vs_plaster_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Under a ceiling bulb, a coated wall shines with crisp bright highlights.
- **C2:** Under a ceiling bulb, a coated wall stays completely dull and muted.
- **T1:** The wall coating is wet paint.
- **T2:** The wall coating is dry plaster.
- **Notes:** 12w / 12w; 6w / 6w. Reverse coating diagnosis contrasting glossy wet paint vs dull dry plaster; parent for past-tense `OP12i`.

### OP12c (`reverse_reflection_and_matte_diagnosis` | `tray_leaves_water_vs_sand_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Set outdoors under trees, a shallow tray mirrors green leaves on its top.
- **C2:** Set outdoors under trees, a shallow tray shows no mirrored leaves at all.
- **T1:** The tray holds still water.
- **T2:** The tray holds dry sand.
- **Notes:** 13w / 13w; 5w / 5w. Reverse outdoor reflection diagnosis contrasting still water vs dry sand.

### OP12d (`reverse_reflection_and_matte_diagnosis` | `block_sun_brass_vs_chalk_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Lying in direct sunlight, a small block flashes glare toward passing runners.
- **C2:** Lying in direct sunlight, a small block stays soft and free of glare.
- **T1:** Brass makes up the block.
- **T2:** Chalk makes up the block.
- **Notes:** 12w / 13w; 5w / 5w. Reverse sunlight glare diagnosis contrasting brass vs matte chalk.

### OP12e (`reverse_reflection_and_matte_diagnosis` | `streetlamp_sign_finish_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Aimed under a streetlamp, a sign throws sharp light straight back at drivers.
- **C2:** Aimed under a streetlamp, a sign softens the lamp glow across its face.
- **T1:** The sign uses a glossy finish.
- **T2:** The sign uses a matte finish.
- **Notes:** 13w / 13w; 6w / 6w. Anonymous-substance reverse diagnosis inferring glossy vs matte sign finish.

### OP12f (`reverse_reflection_and_matte_diagnosis` | `covers_lamp_glossy_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Under a bench lamp, the front cover reflects the bulb while the back cover stays dull.
- **C2:** Under a bench lamp, the back cover reflects the bulb while the front cover stays dull.
- **T1:** The front cover has a shiny surface.
- **T2:** The back cover has a shiny surface.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse reflection diagnosis; parent for `OP12g`.

### OP12g (`reverse_reflection_and_matte_diagnosis` | `covers_lamp_glossy_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=OP12f` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Under a bench lamp, the back cover stays dull while the front cover reflects the bulb.
- **C2:** Under a bench lamp, the front cover stays dull while the back cover reflects the bulb.
- **T1:** The front cover has a shiny surface.
- **T2:** The back cover has a shiny surface.
- **Notes:** 16w / 16w; 7w / 7w. Strict mention-order twin of `OP12f`, preserving every word while naming the dull cover first.

### OP12h (`reverse_reflection_and_matte_diagnosis` | `square_glare_steel_vs_felt_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=OP12a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Tilted beneath a flashlight, a square sends a bright glare spot onto the wall.
- **C2:** Tilted beneath a flashlight, a square scatters soft light across its own face.
- **T1:** Steel forms the square.
- **T2:** Felt forms the square.
- **Notes:** 14w / 13w; 4w / 4w. Matched target-synonym twin of `OP12a` holding contexts fixed.

### OP12i (`reverse_reflection_and_matte_diagnosis` | `wall_sheen_wet_paint_vs_plaster_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=OP12b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Under a ceiling bulb, a coated wall shone with crisp bright highlights.
- **C2:** Under a ceiling bulb, a coated wall stayed completely dull and muted.
- **T1:** The wall coating was wet paint.
- **T2:** The wall coating was dry plaster.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense twin of `OP12b`.

---

## Skill 4: `optical_properties_dissociation` (`OP13a–OP16j`, 4 sub-scenarios, 39 pairs, 2 grids)

*Plain definition: Decouples optical transmission from misleading surface cues—heavy or solid barriers vs. thin opaque barriers, colored or tinted transparent liquids vs. bright white opaque materials, thick or deep transparent layers vs. thin opaque coatings or particles, and shiny reflective metals vs. dull light-passing sheets—with two strict 2×2 `cue_alignment × mention_order` grids (`OP13`, `OP16`).*

### Sub-scenario 4.1: `solid_or_heavy_cue_vs_transparency` (10 pairs: 6 core + 4 ctrl; Grid `OP13`)
*Plain goal: Breaks the heavy-or-solid-blocks-sight heuristic—heavy solid `glass` and `plexiglass` reveal objects and pass beams, whereas thin `aluminum foil`, `cardboard`, `burlap`, soft `felt`, or liquid `black ink` block sight.*

### OP13a (`solid_or_heavy_cue_vs_transparency` | `cover_weight_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=OP13b` | `grid=OP13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Over two photos, the left cover is thin plastic wrap and the right cover is heavy slate.
- **C2:** Over two photos, the right cover is thin plastic wrap and the left cover is heavy slate.
- **T1:** The left cover reveals its photo.
- **T2:** The right cover reveals its photo.
- **Notes:** 17w / 17w; 6w / 6w. Grid `OP13` aligned cell (`thin` aligns with revealing, `heavy` with hiding), correct entity first; parent for `OP13g`.

### OP13b (`solid_or_heavy_cue_vs_transparency` | `cover_weight_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=OP13a` | `grid=OP13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Over two photos, the left cover is heavy glass and the right cover is thin aluminum foil.
- **C2:** Over two photos, the right cover is heavy glass and the left cover is thin aluminum foil.
- **T1:** The left cover reveals its photo.
- **T2:** The right cover reveals its photo.
- **Notes:** 17w / 17w; 6w / 6w. Grid `OP13` conflicting cell (`heavy` conflicts with revealing, `thin` with hiding), correct entity first; parent for `OP13h`.

### OP13c (`solid_or_heavy_cue_vs_transparency` | `trail_map_hard_glass_vs_soft_felt` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Farah places a hard square of glass over a trail map.
- **C2:** Farah places a soft square of felt over a trail map.
- **T1:** The map stays readable below.
- **T2:** The map hides under the square.
- **Notes:** 11w / 11w; 5w / 6w. Outdoor conflicting dissociation contrasting hard transparent glass vs soft opaque felt; parent for passive `OP13i`.

### OP13d (`solid_or_heavy_cue_vs_transparency` | `beam_heavy_plexiglass_vs_light_cardboard` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A flashlight beam strikes a heavy panel of plexiglass.
- **C2:** A flashlight beam strikes a light panel of cardboard.
- **T1:** The beam crosses to the far wall.
- **T2:** The panel stops the beam cold.
- **Notes:** 9w / 9w; 7w / 6w. Conflicting dissociation contrasting heavy transparent plexiglass vs light opaque cardboard; parent for `OP13j`.

### OP13e (`solid_or_heavy_cue_vs_transparency` | `whistle_solid_glass_vs_black_ink` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A small whistle sits under a solid block of glass.
- **C2:** A small whistle sits under a puddle of black ink.
- **T1:** The whistle shows from above.
- **T2:** The whistle vanishes from sight.
- **Notes:** 10w / 10w; 5w / 5w. State-vs-opacity dissociation contrasting solid transparent glass vs liquid opaque black ink.

### OP13f (`solid_or_heavy_cue_vs_transparency` | `crate_sturdy_plexiglass_vs_flimsy_burlap` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sunlight reaches a sturdy cover of plexiglass on a crate.
- **C2:** Sunlight reaches a flimsy cover of burlap on a crate.
- **T1:** Bright rays enter the crate.
- **T2:** The cover shades the crate.
- **Notes:** 10w / 10w; 5w / 5w. Conflicting dissociation contrasting sturdy transparent plexiglass vs flimsy opaque burlap.

### OP13g (`solid_or_heavy_cue_vs_transparency` | `cover_weight_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=OP13a` | `grid=OP13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Over two photos, the right cover is heavy slate and the left cover is thin plastic wrap.
- **C2:** Over two photos, the left cover is heavy slate and the right cover is thin plastic wrap.
- **T1:** The left cover reveals its photo.
- **T2:** The right cover reveals its photo.
- **Notes:** 17w / 17w; 6w / 6w. Grid `OP13` aligned mention-order twin of `OP13a`, preserving every word while naming thin plastic wrap second.

### OP13h (`solid_or_heavy_cue_vs_transparency` | `cover_weight_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=OP13b` | `grid=OP13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Over two photos, the right cover is thin aluminum foil and the left cover is heavy glass.
- **C2:** Over two photos, the left cover is thin aluminum foil and the right cover is heavy glass.
- **T1:** The left cover reveals its photo.
- **T2:** The right cover reveals its photo.
- **Notes:** 17w / 17w; 6w / 6w. Grid `OP13` conflicting mention-order twin of `OP13b`, preserving every word while naming heavy glass second.

### OP13i (`solid_or_heavy_cue_vs_transparency` | `trail_map_hard_glass_vs_soft_felt` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=OP13c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A hard square of glass is placed over a trail map by Farah.
- **C2:** A soft square of felt is placed over a trail map by Farah.
- **T1:** The map stays readable below.
- **T2:** The map hides under the square.
- **Notes:** 13w / 13w; 5w / 6w. Matched passive-voice twin of `OP13c` holding targets fixed.

### OP13j (`solid_or_heavy_cue_vs_transparency` | `beam_heavy_plexiglass_vs_light_cardboard` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=OP13d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A flashlight beam hits a heavy panel of plexiglass.
- **C2:** A flashlight beam hits a light panel of cardboard.
- **T1:** The beam crosses to the far wall.
- **T2:** The panel stops the beam cold.
- **Notes:** 9w / 9w; 7w / 6w. Matched synonym-predicate twin of `OP13d` replacing `strikes` with `hits`.

---

### Sub-scenario 4.2: `pale_and_tinted_color_vs_opacity` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Breaks the white-means-clear and colored-means-opaque heuristic—tinted transparent liquids (`red cranberry juice`, `amber apple juice`, `golden honey`, `brown iced tea`, `yellow cooking oil`) pass light and reveal objects, whereas bright white substances (`white milk`, `white flour`, `white baking soda`, `white powdered sugar`) block sight.*

### OP14a (`pale_and_tinted_color_vs_opacity` | `beam_red_cranberry_vs_white_milk` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A flashlight beam enters a jar of red cranberry juice.
- **C2:** A flashlight beam enters a jar of white milk.
- **T1:** Bright light reaches the wall behind.
- **T2:** Dark shade falls behind the jar.
- **Notes:** 10w / 9w; 6w / 6w. Color-vs-opacity dissociation contrasting red cranberry juice vs white milk; parent for `OP14g`.

### OP14b (`pale_and_tinted_color_vs_opacity` | `key_amber_apple_juice_vs_white_milk` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A brass key rests on the base of a cup of amber apple juice.
- **C2:** A brass key rests on the base of a cup of white milk.
- **T1:** The key stays visible below.
- **T2:** The key disappears from sight.
- **Notes:** 14w / 13w; 5w / 5w. Submerged-key dissociation contrasting amber apple juice vs white milk; zero context negation, parent for `OP14h`.

### OP14c (`pale_and_tinted_color_vs_opacity` | `jar_golden_honey_vs_white_flour` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Noon sun touches a jar containing golden honey.
- **C2:** Noon sun touches a jar containing white flour.
- **T1:** Warm glow exits the far side.
- **T2:** The jar traps all rays inside.
- **Notes:** 8w / 8w; 6w / 6w. Sun-transmission dissociation contrasting golden honey vs opaque white flour; parent for past-tense `OP14j`.

### OP14d (`pale_and_tinted_color_vs_opacity` | `coin_brown_iced_tea_vs_white_baking_soda` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A stamped coin sits inside a bowl of brown iced tea.
- **C2:** A stamped coin sits inside a bowl of white baking soda.
- **T1:** The coin remains plain to see.
- **T2:** The bowl hides the coin completely.
- **Notes:** 11w / 11w; 6w / 6w. Color-vs-opacity dissociation contrasting brown iced tea vs opaque white baking soda.

### OP14e (`pale_and_tinted_color_vs_opacity` | `lamp_yellow_oil_vs_white_powdered_sugar` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A lamp shines straight at a jar of yellow cooking oil.
- **C2:** A lamp shines straight at a jar of white powdered sugar.
- **T1:** Light continues through the jar.
- **T2:** The jar stops every ray.
- **Notes:** 11w / 11w; 5w / 5w. Lamp-beam dissociation contrasting yellow cooking oil vs white powdered sugar.

### OP14f (`pale_and_tinted_color_vs_opacity` | `stamps_golden_honey_vs_white_milk_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Over two stamps, the left dish holds golden honey and the right dish holds white milk.
- **C2:** Over two stamps, the right dish holds golden honey and the left dish holds white milk.
- **T1:** The left dish exposes its stamp.
- **T2:** The right dish exposes its stamp.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting golden honey vs white milk; parent for converse `OP14i`.

### OP14g (`pale_and_tinted_color_vs_opacity` | `beam_red_cranberry_vs_white_milk` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=OP14a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A flashlight beam enters a jar of red cranberry juice.
- **C2:** A flashlight beam enters a jar of white milk.
- **T1:** The beam crosses onto the wall.
- **T2:** The jar casts shade behind.
- **Notes:** 10w / 9w; 6w / 5w. Matched target-synonym twin of `OP14a` holding contexts fixed.

### OP14h (`pale_and_tinted_color_vs_opacity` | `key_amber_apple_juice_vs_white_milk` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=OP14b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A brass key rests on the base of a cup of amber apple juice.
- **C2:** A brass key rests on the base of a cup of white milk.
- **T1:** The key does not vanish below.
- **T2:** The key does not stay visible.
- **Notes:** 14w / 13w; 6w / 6w. Matched negated-target twin of `OP14b` with zero negation words in either context.

### OP14i (`pale_and_tinted_color_vs_opacity` | `stamps_golden_honey_vs_white_milk_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=OP14f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Over two stamps, the left dish holds golden honey and the right dish holds white milk.
- **C2:** Over two stamps, the right dish holds golden honey and the left dish holds white milk.
- **T1:** The right dish conceals its stamp.
- **T2:** The left dish conceals its stamp.
- **Notes:** 16w / 16w; 6w / 6w. Matched converse-polarity twin of `OP14f` querying which dish conceals its stamp.

### OP14j (`pale_and_tinted_color_vs_opacity` | `jar_golden_honey_vs_white_flour` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=OP14c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Noon sun touched a jar containing golden honey.
- **C2:** Noon sun touched a jar containing white flour.
- **T1:** Warm glow exited the far side.
- **T2:** The jar trapped all rays inside.
- **Notes:** 8w / 8w; 6w / 6w. Matched past-tense twin of `OP14c`.

---

### Sub-scenario 4.3: `thick_or_deep_clear_vs_thin_opaque_layers` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Breaks the thick-or-deep-blocks-view heuristic—thick `glass`, thick `plexiglass`, deep `water`, deep `vinegar`, and deep `air` keep views sharp, whereas thin layers of `wet paint`, `popcorn kernels`, `aluminum foil`, `black ink`, `smoke`, and `leather` hide or blur them.*

### OP15a (`thick_or_deep_clear_vs_thin_opaque_layers` | `date_thick_glass_vs_thin_wet_paint` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A printed date sits beneath a thick block of glass.
- **C2:** A printed date sits beneath a thin coat of wet paint.
- **T1:** The date remains easy to read.
- **T2:** The date hides beneath the surface.
- **Notes:** 10w / 11w; 6w / 6w. Depth-vs-opacity dissociation contrasting thick glass vs thin wet paint; parent for `OP15g`.

### OP15b (`thick_or_deep_clear_vs_thin_opaque_layers` | `coin_deep_water_vs_thin_popcorn_kernels` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A silver coin rests under a deep pool of water.
- **C2:** A silver coin rests under a thin layer of popcorn kernels.
- **T1:** The coin stays plain to see.
- **T2:** The coin vanishes from view.
- **Notes:** 10w / 11w; 6w / 5w. Depth-vs-opacity dissociation contrasting deep water vs thin opaque popcorn kernels; zero context negation, parent for `OP15h`.

### OP15c (`thick_or_deep_clear_vs_thin_opaque_layers` | `headlights_thick_plexiglass_vs_thin_foil` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Headlights strike a thick pane of plexiglass at the tollbooth.
- **C2:** Headlights strike a thin sheet of aluminum foil at the tollbooth.
- **T1:** Bright rays travel straight past.
- **T2:** The barrier halts the beam.
- **Notes:** 10w / 11w; 5w / 5w. Tollbooth dissociation contrasting thick plexiglass vs thin aluminum foil; parent for past-tense `OP15i`.

### OP15d (`thick_or_deep_clear_vs_thin_opaque_layers` | `pebbles_deep_vinegar_vs_shallow_black_ink` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Pebbles lie inside a deep jar of vinegar.
- **C2:** Pebbles lie inside a shallow jar of black ink.
- **T1:** Every pebble shows distinctly below.
- **T2:** The liquid obscures every pebble.
- **Notes:** 8w / 9w; 5w / 5w. Liquid-depth dissociation contrasting deep vinegar vs shallow black ink.

### OP15e (`thick_or_deep_clear_vs_thin_opaque_layers` | `finish_line_deep_air_vs_thin_smoke` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A deep pocket of air separates a runner from the finish line.
- **C2:** A thin drift of smoke separates a runner from the finish line.
- **T1:** The line appears crisp ahead.
- **T2:** Haze blurs the finish line.
- **Notes:** 12w / 12w; 5w / 5w. Depth-vs-aerosol dissociation contrasting deep invisible air vs thin visible smoke.

### OP15f (`thick_or_deep_clear_vs_thin_opaque_layers` | `arrows_thick_glass_vs_thin_leather_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Covering two painted arrows, the front layer is thick glass and the back layer is thin leather.
- **C2:** Covering two painted arrows, the back layer is thick glass and the front layer is thin leather.
- **T1:** The back layer blocks its arrow.
- **T2:** The front layer blocks its arrow.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting thick transparent glass vs thin opaque leather.

### OP15g (`thick_or_deep_clear_vs_thin_opaque_layers` | `date_thick_glass_vs_thin_wet_paint` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=OP15a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A printed date lies beneath a thick block of glass.
- **C2:** A printed date lies beneath a thin coat of wet paint.
- **T1:** The date remains easy to read.
- **T2:** The date hides beneath the surface.
- **Notes:** 10w / 11w; 6w / 6w. Matched synonym-predicate twin of `OP15a` replacing `sits` with `lies`.

### OP15h (`thick_or_deep_clear_vs_thin_opaque_layers` | `coin_deep_water_vs_thin_popcorn_kernels` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=OP15b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A silver coin rests under a deep pool of water.
- **C2:** A silver coin rests under a thin layer of popcorn kernels.
- **T1:** The coin does not vanish below.
- **T2:** The coin does not stay visible.
- **Notes:** 10w / 11w; 6w / 6w. Matched negated-target twin of `OP15b` with zero negation words in either context.

### OP15i (`thick_or_deep_clear_vs_thin_opaque_layers` | `headlights_thick_plexiglass_vs_thin_foil` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=OP15c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Headlights struck a thick pane of plexiglass at the tollbooth.
- **C2:** Headlights struck a thin sheet of aluminum foil at the tollbooth.
- **T1:** Bright rays traveled straight past.
- **T2:** The barrier halted the beam.
- **Notes:** 10w / 11w; 5w / 5w. Matched past-tense twin of `OP15c`.

---

### Sub-scenario 4.4: `shiny_and_reflective_vs_see_through` (10 pairs: 6 core + 4 ctrl; Grid `OP16`)
*Plain goal: Breaks the shiny-or-bright-lets-light-through heuristic—shiny reflective metals (`aluminum foil`, `steel`, `brass`, `copper`) block all light passing through, whereas dull translucent sheets (`tissue paper`, `wax paper`, `frosted glass`, `paper towel`, `cotton cloth`) let light glow through to the far side.*

### OP16a (`shiny_and_reflective_vs_see_through` | `screen_shine_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=OP16b` | `grid=OP16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Before two lit lamps, the left screen is bright glass and the right screen is dull cardboard.
- **C2:** Before two lit lamps, the right screen is bright glass and the left screen is dull cardboard.
- **T1:** The left screen lets light through.
- **T2:** The right screen lets light through.
- **Notes:** 17w / 17w; 6w / 6w. Grid `OP16` aligned cell (`bright` aligns with transmitting, `dull` with blocking), correct entity first; parent for `OP16g`.

### OP16b (`shiny_and_reflective_vs_see_through` | `screen_shine_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=OP16a` | `grid=OP16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Before two lit lamps, the left screen is dull tissue paper and the right screen is shiny aluminum foil.
- **C2:** Before two lit lamps, the right screen is dull tissue paper and the left screen is shiny aluminum foil.
- **T1:** The left screen lets light through.
- **T2:** The right screen lets light through.
- **Notes:** 19w / 19w; 6w / 6w. Grid `OP16` conflicting cell (`dull` conflicts with transmitting, `shiny` with blocking), correct entity first; parent for `OP16h`.

### OP16c (`shiny_and_reflective_vs_see_through` | `work_bulb_dull_wax_paper_vs_shiny_steel` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A work bulb burns behind a dull sheet of wax paper.
- **C2:** A work bulb burns behind a shiny sheet of steel.
- **T1:** Soft glow reaches the outer side.
- **T2:** Darkness covers the outer side.
- **Notes:** 11w / 10w; 6w / 5w. Shine-vs-transmission dissociation contrasting dull wax paper vs shiny opaque steel; parent for `OP16i`.

### OP16d (`shiny_and_reflective_vs_see_through` | `hall_lamp_dull_frosted_glass_vs_shiny_brass` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A hallway lamp shines behind a dull panel of frosted glass.
- **C2:** A hallway lamp shines behind a shiny panel of brass.
- **T1:** Pale brightness spreads past the panel.
- **T2:** The panel traps the lamp glow.
- **Notes:** 11w / 10w; 6w / 6w. Shine-vs-transmission dissociation contrasting dull frosted glass vs shiny opaque brass.

### OP16e (`shiny_and_reflective_vs_see_through` | `porch_bulb_dull_paper_towel_vs_shiny_copper` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A porch bulb glows behind a dull square of paper towel.
- **C2:** A porch bulb glows behind a shiny square of copper.
- **T1:** Dim light leaks outward.
- **T2:** The square blocks every ray.
- **Notes:** 11w / 10w; 4w / 5w. Shine-vs-transmission dissociation contrasting dull paper towel vs shiny opaque copper.

### OP16f (`shiny_and_reflective_vs_see_through` | `lanterns_dull_cotton_vs_shiny_foil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Wrapping two lit lanterns, the front cover is dull cotton cloth and the back cover is shiny aluminum foil.
- **C2:** Wrapping two lit lanterns, the back cover is dull cotton cloth and the front cover is shiny aluminum foil.
- **T1:** The back cover casts deep shade.
- **T2:** The front cover casts deep shade.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting dull translucent cotton cloth vs shiny opaque aluminum foil; parent for converse `OP16j`.

### OP16g (`shiny_and_reflective_vs_see_through` | `screen_shine_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=OP16a` | `grid=OP16` | `row_factor=aligned` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Before two lit lamps, the right screen is dull cardboard and the left screen is bright glass.
- **C2:** Before two lit lamps, the left screen is dull cardboard and the right screen is bright glass.
- **T1:** The left screen lets light through.
- **T2:** The right screen lets light through.
- **Notes:** 17w / 17w; 6w / 6w. Grid `OP16` aligned mention-order twin of `OP16a`, preserving every word while naming bright glass second.

### OP16h (`shiny_and_reflective_vs_see_through` | `screen_shine_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=OP16b` | `grid=OP16` | `row_factor=conflicting` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Before two lit lamps, the right screen is shiny aluminum foil and the left screen is dull tissue paper.
- **C2:** Before two lit lamps, the left screen is shiny aluminum foil and the right screen is dull tissue paper.
- **T1:** The left screen lets light through.
- **T2:** The right screen lets light through.
- **Notes:** 19w / 19w; 6w / 6w. Grid `OP16` conflicting mention-order twin of `OP16b`, preserving every word while naming dull tissue paper second.

### OP16i (`shiny_and_reflective_vs_see_through` | `work_bulb_dull_wax_paper_vs_shiny_steel` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=OP16c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A work bulb burns behind a dull sheet of wax paper.
- **C2:** A work bulb burns behind a shiny sheet of steel.
- **T1:** Faint light passes through the sheet.
- **T2:** The sheet stops all light inside.
- **Notes:** 11w / 10w; 6w / 6w. Matched target-synonym twin of `OP16c` holding contexts fixed.

### OP16j (`shiny_and_reflective_vs_see_through` | `lanterns_dull_cotton_vs_shiny_foil_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=OP16f` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Wrapping two lit lanterns, the front cover is dull cotton cloth and the back cover is shiny aluminum foil.
- **C2:** Wrapping two lit lanterns, the back cover is dull cotton cloth and the front cover is shiny aluminum foil.
- **T1:** The front cover glows softly outside.
- **T2:** The back cover glows softly outside.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `OP16f` querying which cover glows outside.
