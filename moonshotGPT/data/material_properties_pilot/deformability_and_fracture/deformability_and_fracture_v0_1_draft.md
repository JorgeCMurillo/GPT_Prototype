# Deformability and fracture family draft — v0.1 (118 pairs: 64 core + 54 matched controls; 2 grids)

Unscored design draft for `deformability_and_fracture`, Family 3 of 5 planned families in the `material_properties_pilot` domain (`states_of_matter_and_compressibility`, `permeability_filtration_and_containment`, `deformability_and_fracture`, `hardness_and_surface_resistance`, `optical_properties`).

- **Weighting:** `domain (material_properties) -> family (deformability_and_fracture) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **rigidity vs. flexibility and permanent plastic molding, brittle fracture vs. tough impact survival, tensile tearing and wet structural weakening, and deformability/fracture cue dissociations** across everyday materials from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No elastic rebound, bouncing, or springing back** → covered in `physical_dynamics_pilot` (`elasticity_and_restoring_motion`).
  - **No bulk volume compression of gases or porous air pockets** → covered in Family 1 (`states_of_matter_and_compressibility`).
  - **No waterproof seepage, soaking, or sieving contrasts** → covered in Family 2 (`permeability_filtration_and_containment`); wet weakening here tests **structural collapse/tearing under load**, not keeping objects dry.
  - **No surface scratching, sharp-tool cutting, or puncture resistance** → deferred to Family 4 (`hardness_and_surface_resistance`).
- **Scene minimalism & length caps:** Default to **1 material/object + 1 environment/support** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Hold thickness matched whenever contrasting flexible sheets against metals or rigid panels. Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"` or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `rigidity_flexibility_and_plastic_molding` | `draping_and_conforming_over_edges`, `folding_and_rolling_sheets`, `plastic_molding_and_holding_shape`, `reverse_rigid_vs_flexible_or_malleable` | Drafted | `DF01a–DF04g` | 29 (16 core + 13 ctrl) |
| `brittle_fracture_vs_tough_impact` | `dropped_on_hard_ground`, `snapping_under_bending`, `crushing_and_hammer_strikes`, `reverse_brittle_vs_tough_diagnosis` | Drafted | `DF05a–DF08g` | 29 (16 core + 13 ctrl) |
| `tear_and_pull_resistance_and_wet_weakening` | `hand_tearing_sheets`, `carrying_loads_without_ripping`, `wet_weakening_of_paper_and_cardboard`, `reverse_tear_strength_diagnosis` | Drafted | `DF09a–DF12g` | 29 (16 core + 13 ctrl) |
| `deformability_and_fracture_dissociation` | `hard_and_rigid_vs_shatterproof`, `thin_flexible_sheet_vs_easy_to_tear`, `metal_cue_vs_tearing_and_yielding`, `dry_strength_and_rigidity_vs_wet_collapse` | Drafted | `DF13a–DF16h` | 31 (16 core + 15 ctrl; 2 grids) |
| **Total** | **16 sub-scenarios drafted** | **Drafted** | **`DF01a–DF16h`** | **118 (64 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (52 base + 2 grid-supplement = 54 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (8 base + 2 grid supplement):** `DF01d↔DF01e`, `DF04d↔DF04e`, `DF05d↔DF05e`, `DF08d↔DF08e`, `DF09d↔DF09e`, `DF12d↔DF12e`, `DF13a↔DF13e`, `DF13b↔DF13f`, `DF16a↔DF16e` *(supplement)*, `DF16b↔DF16f` *(supplement)*
- **`context_voice=passive` (4):** `DF01a↔DF01f`, `DF05a↔DF05f`, `DF09a↔DF09f`, `DF13c↔DF13g`
- **`synonym_predicate` (8):** `DF02a↔DF02e`, `DF03a↔DF03e`, `DF06a↔DF06e`, `DF07a↔DF07e`, `DF10a↔DF10e`, `DF11a↔DF11e`, `DF13d↔DF13h`, `DF15a↔DF15e`
- **`target_synonym` (8):** `DF01b↔DF01g`, `DF04a↔DF04f`, `DF05b↔DF05g`, `DF08a↔DF08f`, `DF09b↔DF09g`, `DF12a↔DF12f`, `DF14a↔DF14e`, `DF16c↔DF16g`
- **`target_form=negated` (8, zero context negation):** `DF02b↔DF02f`, `DF03b↔DF03f`, `DF06b↔DF06f`, `DF07b↔DF07f`, `DF10b↔DF10f`, `DF11b↔DF11f`, `DF14b↔DF14f`, `DF15b↔DF15f`
- **`target_polarity=converse` (8):** `DF02d↔DF02g`, `DF03d↔DF03h`, `DF06d↔DF06g`, `DF07d↔DF07h`, `DF10d↔DF10g`, `DF11d↔DF11h`, `DF14d↔DF14g`, `DF16d↔DF16h`
- **`tense=past` (8):** `DF03c↔DF03g`, `DF04b↔DF04g`, `DF07c↔DF07g`, `DF08b↔DF08g`, `DF11c↔DF11g`, `DF12b↔DF12g`, `DF14c↔DF14h`, `DF15c↔DF15g`
- **Strict 2×2 dissociation grids (2):** `DF13` (`DF13a/b/e/f`, `cue_alignment × mention_order`), `DF16` (`DF16a/b/e/f`, `cue_alignment × mention_order`)

---

## Skill 1: `rigidity_flexibility_and_plastic_molding` (`DF01a–DF04g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether materials yield smoothly under gravity or hand force—draping over edges, folding and rolling into coils, or permanently holding a hand-molded shape—versus rigid solids that stay stiff and unchanged, without breakage or elastic snap-back.*

### Sub-scenario 1.1: `draping_and_conforming_over_edges` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Flexible sheets and strips (`cotton cloth`, `silicone`, `vinyl tarp`, `felt`) droop and conform over edges and curves under their own weight, whereas rigid solids (`oak wood`, `slate`, `glass`) stay straight and stiff.*

### DF01a (`draping_and_conforming_over_edges` | `cotton_cloth_vs_oak_wood_edge` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Hugo lays a strip of cotton cloth halfway off a table edge.
- **C2:** Hugo lays a strip of oak wood halfway off a table edge.
- **T1:** The free end droops down.
- **T2:** The free end stays straight.
- **Notes:** 12w / 12w; 5w / 5w. Household overhang baseline contrasting flexible cotton cloth vs rigid oak wood; parent for passive `DF01f`.

### DF01b (`draping_and_conforming_over_edges` | `silicone_vs_slate_round_pipe` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Priya sets a square of silicone across a round pipe.
- **C2:** Priya sets a square of slate across a round pipe.
- **T1:** The square drapes around the pipe.
- **T2:** The square balances stiffly on top.
- **Notes:** 10w / 10w; 6w / 6w. Workshop curve-draping baseline contrasting flexible silicone vs rigid slate; parent for `DF01g`.

### DF01c (`draping_and_conforming_over_edges` | `vinyl_tarp_vs_glass_curved_rail` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Jude sets a band of vinyl tarp over a curved rail.
- **C2:** Jude sets a band of glass over a curved rail.
- **T1:** The band conforms to the curve.
- **T2:** The band keeps a stiff line.
- **Notes:** 11w / 10w; 6w / 6w. Outdoor rail baseline contrasting flexible vinyl tarp vs rigid glass.

### DF01d (`draping_and_conforming_over_edges` | `swatches_felt_vs_slate_rail_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Laid over a fence rail, the red swatch is felt and the blue swatch is slate.
- **C2:** Laid over a fence rail, the blue swatch is felt and the red swatch is slate.
- **T1:** The red swatch hangs downward.
- **T2:** The blue swatch hangs downward.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting draping felt vs rigid slate swatches; parent for `DF01e`.

### DF01e (`draping_and_conforming_over_edges` | `swatches_felt_vs_slate_rail_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=DF01d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Laid over a fence rail, the blue swatch is slate and the red swatch is felt.
- **C2:** Laid over a fence rail, the red swatch is slate and the blue swatch is felt.
- **T1:** The red swatch hangs downward.
- **T2:** The blue swatch hangs downward.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `DF01d`, preserving every word while naming rigid slate first.

### DF01f (`draping_and_conforming_over_edges` | `cotton_cloth_vs_oak_wood_edge` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=DF01a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A strip of cotton cloth is laid halfway off a table edge by Hugo.
- **C2:** A strip of oak wood is laid halfway off a table edge by Hugo.
- **T1:** The free end droops down.
- **T2:** The free end stays straight.
- **Notes:** 14w / 14w; 5w / 5w. Matched passive-voice twin of `DF01a` holding targets fixed.

### DF01g (`draping_and_conforming_over_edges` | `silicone_vs_slate_round_pipe` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=DF01b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Priya sets a square of silicone across a round pipe.
- **C2:** Priya sets a square of slate across a round pipe.
- **T1:** The square hugs the curved pipe.
- **T2:** The square rests straight on top.
- **Notes:** 10w / 10w; 6w / 6w. Matched target-synonym twin of `DF01b` holding contexts fixed.

---

### Sub-scenario 1.2: `folding_and_rolling_sheets` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Flexible materials (`leather`, `canvas`, `paper`, `rubber`) coil, fold, or loop smoothly under active hand bending, whereas thickness-matched rigid materials (`steel`, `oak wood`, `ceramic`, `iron`) stay straight and unbent.*

### DF02a (`folding_and_rolling_sheets` | `thick_leather_vs_steel_coil` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Mina tries to roll a thick strip of leather into a coil by hand.
- **C2:** Mina tries to roll a thick strip of steel into a coil by hand.
- **T1:** The strip coils into a roll.
- **T2:** The strip stays stiffly straight.
- **Notes:** 14w / 14w; 6w / 5w. Thickness-matched rolling baseline contrasting flexible leather vs rigid steel; parent for `DF02e`.

### DF02b (`folding_and_rolling_sheets` | `thick_canvas_vs_oak_wood_fold` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Omar presses both ends of a thick rectangle of canvas together by hand.
- **C2:** Omar presses both ends of a thick rectangle of oak wood together by hand.
- **T1:** The rectangle folds in half.
- **T2:** The rectangle remains unbent.
- **Notes:** 13w / 14w; 5w / 4w. Thickness-matched folding baseline contrasting woven canvas vs oak wood with zero context negation; parent for `DF02f`.

### DF02c (`folding_and_rolling_sheets` | `paper_vs_ceramic_backpack_curl` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Ines pushes the ends of a sheet of paper inward to fit a backpack.
- **C2:** Ines pushes the ends of a sheet of ceramic inward to fit a backpack.
- **T1:** The sheet bends into a curve.
- **T2:** The sheet resists curving inward.
- **Notes:** 14w / 14w; 6w / 5w. Transit packing baseline contrasting flexible paper vs rigid ceramic.

### DF02d (`folding_and_rolling_sheets` | `straps_rubber_vs_iron_loop_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Pulled end to end by hand, the tan strap is thick rubber and the gray strap is thick iron.
- **C2:** Pulled end to end by hand, the gray strap is thick rubber and the tan strap is thick iron.
- **T1:** The tan strap loops around easily.
- **T2:** The gray strap loops around easily.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting thickness-matched rubber vs iron straps; parent for `DF02g`.

### DF02e (`folding_and_rolling_sheets` | `thick_leather_vs_steel_coil` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DF02a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Mina works to curl a thick strip of leather into a roll by hand.
- **C2:** Mina works to curl a thick strip of steel into a roll by hand.
- **T1:** The strip coils into a roll.
- **T2:** The strip stays stiffly straight.
- **Notes:** 14w / 14w; 6w / 5w. Matched synonym-predicate twin of `DF02a` holding targets fixed.

### DF02f (`folding_and_rolling_sheets` | `thick_canvas_vs_oak_wood_fold` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DF02b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Omar presses both ends of a thick rectangle of canvas together by hand.
- **C2:** Omar presses both ends of a thick rectangle of oak wood together by hand.
- **T1:** The rectangle does not stay rigid.
- **T2:** The rectangle does not fold over.
- **Notes:** 13w / 14w; 6w / 6w. Matched negated-target twin of `DF02b` with zero negation in contexts.

### DF02g (`folding_and_rolling_sheets` | `straps_rubber_vs_iron_loop_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DF02d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Pulled end to end by hand, the tan strap is thick rubber and the gray strap is thick iron.
- **C2:** Pulled end to end by hand, the gray strap is thick rubber and the tan strap is thick iron.
- **T1:** The gray strap keeps a straight line.
- **T2:** The tan strap keeps a straight line.
- **Notes:** 19w / 19w; 7w / 7w. Matched target-polarity converse of `DF02d` querying the thick iron strap on identical contexts.

---

### Sub-scenario 1.3: `plastic_molding_and_holding_shape` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Soft plastic solids (`modeling clay`, `putty`, `cold butter`, `soft wax`) reshape permanently under hand or spoon pressure without snapping back, whereas rigid solids (`brick`, `granite`, `ceramic`, `concrete`) keep their original form unchanged.*

### DF03a (`plastic_molding_and_holding_shape` | `modeling_clay_vs_brick_palms` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Caleb rolls a lump of modeling clay between both palms.
- **C2:** Caleb rolls a lump of brick between both palms.
- **T1:** The lump stretches into a rope.
- **T2:** The lump keeps its blocky form.
- **Notes:** 10w / 9w; 6w / 6w. Permanent plastic shaping baseline contrasting modeling clay vs rigid brick; parent for `DF03e`.

### DF03b (`plastic_molding_and_holding_shape` | `putty_vs_granite_pinch` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Zoe pinches a chunk of putty between her fingers.
- **C2:** Zoe pinches a chunk of granite between her fingers.
- **T1:** The chunk molds to her grip.
- **T2:** The chunk stays firm in her grip.
- **Notes:** 9w / 9w; 6w / 7w. Workshop molding baseline contrasting soft putty vs rigid granite with zero context negation; parent for `DF03f`.

### DF03c (`plastic_molding_and_holding_shape` | `cold_butter_vs_ceramic_spoon` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Rita presses a spoon firmly into a block of cold butter.
- **C2:** Rita presses a spoon firmly into a block of ceramic.
- **T1:** The block yields and takes a hollow.
- **T2:** The block holds its original outline.
- **Notes:** 11w / 10w; 7w / 6w. Kitchen plastic-yielding contrast between cold butter vs rigid ceramic; parent for past-tense `DF03g`.

### DF03d (`plastic_molding_and_holding_shape` | `chunks_wax_vs_concrete_curb_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Squeezed firmly by hand on a curb, the left chunk is soft wax and the right chunk is concrete.
- **C2:** Squeezed firmly by hand on a curb, the right chunk is soft wax and the left chunk is concrete.
- **T1:** The left chunk reshapes permanently.
- **T2:** The right chunk reshapes permanently.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting soft wax vs concrete chunks; parent for `DF03h`.

### DF03e (`plastic_molding_and_holding_shape` | `modeling_clay_vs_brick_palms` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DF03a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Caleb rubs a lump of modeling clay between his hands.
- **C2:** Caleb rubs a lump of brick between his hands.
- **T1:** The lump stretches into a rope.
- **T2:** The lump keeps its blocky form.
- **Notes:** 10w / 9w; 6w / 6w. Matched synonym-predicate twin of `DF03a` holding targets fixed.

### DF03f (`plastic_molding_and_holding_shape` | `putty_vs_granite_pinch` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DF03b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Zoe pinches a chunk of putty between her fingers.
- **C2:** Zoe pinches a chunk of granite between her fingers.
- **T1:** The chunk does not keep its old shape.
- **T2:** The chunk does not yield to fingers.
- **Notes:** 9w / 9w; 8w / 7w. Matched negated-target twin of `DF03b` with zero negation in contexts.

### DF03g (`plastic_molding_and_holding_shape` | `cold_butter_vs_ceramic_spoon` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=DF03c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Rita pressed a spoon firmly into a block of cold butter.
- **C2:** Rita pressed a spoon firmly into a block of ceramic.
- **T1:** The block yielded and took a hollow.
- **T2:** The block held its original outline.
- **Notes:** 11w / 10w; 7w / 6w. Matched past-tense twin of `DF03c`.

### DF03h (`plastic_molding_and_holding_shape` | `chunks_wax_vs_concrete_curb_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DF03d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Squeezed firmly by hand on a curb, the left chunk is soft wax and the right chunk is concrete.
- **C2:** Squeezed firmly by hand on a curb, the right chunk is soft wax and the left chunk is concrete.
- **T1:** The right chunk remains unchanged.
- **T2:** The left chunk remains unchanged.
- **Notes:** 19w / 19w; 5w / 5w. Matched target-polarity converse of `DF03d` querying the concrete chunk on identical contexts.

---

### Sub-scenario 1.4: `reverse_rigid_vs_flexible_or_malleable` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether a strip droops over an edge or stays straight, or whether a lump reshapes and holds a new curve under hand pressure, reveals either the hidden material or whether it is flexible/moldable vs rigid.*

### DF04a (`reverse_rigid_vs_flexible_or_malleable` | `strip_overhang_cotton_vs_oak_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set halfway past a table edge, a strip droops down toward the floor.
- **C2:** Set halfway past a table edge, a strip sticks straight out into the air.
- **T1:** The strip consists of cotton cloth.
- **T2:** The strip consists of oak wood.
- **Notes:** 13w / 14w; 6w / 6w. Reverse material diagnosis from overhanging strip draping vs staying straight; parent for `DF04f`.

### DF04b (`reverse_rigid_vs_flexible_or_malleable` | `lump_palms_clay_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Squeezed between both palms, a lump reshapes smoothly and keeps the new curve.
- **C2:** Squeezed between both palms, a lump stays hard and keeps its blocky form.
- **T1:** The lump is modeling clay.
- **T2:** The lump is granite.
- **Notes:** 13w / 13w; 5w / 4w. Reverse material diagnosis from permanent plastic reshaping vs rigid resistance; parent for past-tense `DF04g`.

### DF04c (`reverse_rigid_vs_flexible_or_malleable` | `piece_thumbs_moldable_vs_rigid_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Pressed between two thumbs, a piece bends smoothly and holds the new crease.
- **C2:** Pressed between two thumbs, a piece resists pressure and stays completely straight.
- **T1:** The piece is moldable.
- **T2:** The piece is rigid.
- **Notes:** 13w / 12w; 4w / 4w. Anonymous-substance reverse diagnostic on permanent creasing vs rigid resistance.

### DF04d (`reverse_rigid_vs_flexible_or_malleable` | `bands_post_drape_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Laid over a post, the brown band drapes down the sides while the gray band juts straight out.
- **C2:** Laid over a post, the gray band drapes down the sides while the brown band juts straight out.
- **T1:** The brown band bends easily.
- **T2:** The gray band bends easily.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `DF04e`.

### DF04e (`reverse_rigid_vs_flexible_or_malleable` | `bands_post_drape_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=DF04d` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Laid over a post, the gray band juts straight out while the brown band drapes down the sides.
- **C2:** Laid over a post, the brown band juts straight out while the gray band drapes down the sides.
- **T1:** The brown band bends easily.
- **T2:** The gray band bends easily.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `DF04d`, preserving every word while naming the rigid band first.

### DF04f (`reverse_rigid_vs_flexible_or_malleable` | `strip_overhang_cotton_vs_oak_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=DF04a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set halfway past a table edge, a strip droops down toward the floor.
- **C2:** Set halfway past a table edge, a strip sticks straight out into the air.
- **T1:** Cotton cloth forms the strip.
- **T2:** Oak wood forms the strip.
- **Notes:** 13w / 14w; 5w / 5w. Matched target-synonym twin of `DF04a` holding contexts fixed.

### DF04g (`reverse_rigid_vs_flexible_or_malleable` | `lump_palms_clay_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=DF04b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Squeezed between both palms, a lump reshaped smoothly and kept the new curve.
- **C2:** Squeezed between both palms, a lump stayed hard and kept its blocky form.
- **T1:** The lump was modeling clay.
- **T2:** The lump was granite.
- **Notes:** 13w / 13w; 5w / 4w. Matched past-tense twin of `DF04b`.

---

## Skill 2: `brittle_fracture_vs_tough_impact` (`DF05a–DF08g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests fracture under drops, sharp bending, and direct strikes or crushing—whether brittle solids (`ceramic`, `glass`, `unglazed clay`, `hard candy`, `dry pasta`, `chalk`, `charcoal`, `dry plaster`, `eggshell`, `slate`) shatter, snap, or crumble into pieces, whereas tough or ductile solids (`steel`, `hard plastic`, `aluminum`, `rubber`, `copper`, `silicone`, `leather`, `oak wood`, `brass`) survive intact.*

### Sub-scenario 2.1: `dropped_on_hard_ground` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Dropped onto concrete, pavement, or stone, brittle objects (`ceramic`, `glass`, `unglazed clay`, `hard candy`) shatter or crack apart, whereas tough objects (`steel`, `hard plastic`, `aluminum`, `rubber`) stay in one piece.*

### DF05a (`dropped_on_hard_ground` | `ceramic_vs_steel_mug_concrete` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nadia drops a ceramic mug off a counter onto concrete.
- **C2:** Nadia drops a steel mug off a counter onto concrete.
- **T1:** The mug shatters into pieces.
- **T2:** The mug stays in one piece.
- **Notes:** 10w / 10w; 5w / 6w. Household drop baseline contrasting brittle ceramic vs tough steel mug; parent for passive `DF05f`.

### DF05b (`dropped_on_hard_ground` | `glass_vs_hard_plastic_plate_pavement` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Devon lets a glass plate fall from waist height onto pavement.
- **C2:** Devon lets a hard plastic plate fall from waist height onto pavement.
- **T1:** The plate breaks apart on impact.
- **T2:** The plate remains whole on impact.
- **Notes:** 11w / 12w; 6w / 6w. Pavement drop baseline contrasting brittle glass vs tough hard plastic; parent for `DF05g`.

### DF05c (`dropped_on_hard_ground` | `unglazed_clay_vs_aluminum_planter` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A gust knocks an unglazed clay planter off a stone ledge.
- **C2:** A gust knocks an aluminum planter off a stone ledge.
- **T1:** The planter splits into jagged chunks.
- **T2:** The planter holds together intact.
- **Notes:** 11w / 10w; 6w / 5w. Outdoor drop contrast between brittle unglazed clay vs tough aluminum planter.

### DF05d (`dropped_on_hard_ground` | `discs_hard_candy_vs_rubber_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tossed onto concrete, the red disc is hard candy and the blue disc is rubber.
- **C2:** Tossed onto concrete, the blue disc is hard candy and the red disc is rubber.
- **T1:** The red disc cracks apart.
- **T2:** The blue disc cracks apart.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting brittle hard candy vs tough rubber discs; parent for `DF05e`.

### DF05e (`dropped_on_hard_ground` | `discs_hard_candy_vs_rubber_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=DF05d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tossed onto concrete, the blue disc is rubber and the red disc is hard candy.
- **C2:** Tossed onto concrete, the red disc is rubber and the blue disc is hard candy.
- **T1:** The red disc cracks apart.
- **T2:** The blue disc cracks apart.
- **Notes:** 15w / 15w; 5w / 5w. Strict mention-order twin of `DF05d`, preserving every word while naming rubber first.

### DF05f (`dropped_on_hard_ground` | `ceramic_vs_steel_mug_concrete` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=DF05a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A ceramic mug is dropped off a counter onto concrete by Nadia.
- **C2:** A steel mug is dropped off a counter onto concrete by Nadia.
- **T1:** The mug shatters into pieces.
- **T2:** The mug stays in one piece.
- **Notes:** 12w / 12w; 5w / 6w. Matched passive-voice twin of `DF05a` holding targets fixed.

### DF05g (`dropped_on_hard_ground` | `glass_vs_hard_plastic_plate_pavement` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=DF05b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Devon lets a glass plate fall from waist height onto pavement.
- **C2:** Devon lets a hard plastic plate fall from waist height onto pavement.
- **T1:** The plate fractures into shards.
- **T2:** The plate survives in one piece.
- **Notes:** 11w / 12w; 5w / 6w. Matched target-synonym twin of `DF05b` holding contexts fixed.

---

### Sub-scenario 2.2: `snapping_under_bending` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Bent sharply by hand, slender brittle rods and sticks (`dry pasta`, `chalk`, `charcoal`, `hard candy`) snap into separate halves, whereas flexible or ductile rods (`rubber`, `copper`, `silicone`, `leather`) bend while staying joined.*

### DF06a (`snapping_under_bending` | `dry_pasta_vs_rubber_stick_bend` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Priya bends a stick of dry pasta sharply with both hands.
- **C2:** Priya bends a stick of rubber sharply with both hands.
- **T1:** The stick snaps into halves.
- **T2:** The stick curves in one piece.
- **Notes:** 11w / 10w; 5w / 6w. Kitchen bending-fracture baseline contrasting brittle dry pasta vs flexible rubber; parent for `DF06e`.

### DF06b (`snapping_under_bending` | `chalk_vs_copper_thin_rod_bend` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Jude bends a thin rod of chalk sharply at the middle.
- **C2:** Jude bends a thin rod of copper sharply at the middle.
- **T1:** The rod breaks in two.
- **T2:** The rod bends intact.
- **Notes:** 11w / 11w; 5w / 4w. Workshop bending contrast between brittle chalk vs ductile copper with zero context negation; parent for `DF06f`.

### DF06c (`snapping_under_bending` | `charcoal_vs_silicone_stick_twist` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Ines twists a slender stick of charcoal sharply between her thumbs.
- **C2:** Ines twists a slender stick of silicone sharply between her thumbs.
- **T1:** The stick fractures apart.
- **T2:** The stick yields in one piece.
- **Notes:** 11w / 11w; 4w / 6w. Outdoor camp contrast between brittle charcoal vs flexible silicone stick.

### DF06d (`snapping_under_bending` | `sticks_hard_candy_vs_leather_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Bent sharply by hand, the tan stick is hard candy and the gray stick is leather.
- **C2:** Bent sharply by hand, the gray stick is hard candy and the tan stick is leather.
- **T1:** The tan stick splits in two.
- **T2:** The gray stick splits in two.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting brittle hard candy vs flexible leather sticks; parent for `DF06g`.

### DF06e (`snapping_under_bending` | `dry_pasta_vs_rubber_stick_bend` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DF06a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Priya flexes a stick of dry pasta hard between both hands.
- **C2:** Priya flexes a stick of rubber hard between both hands.
- **T1:** The stick snaps into halves.
- **T2:** The stick curves in one piece.
- **Notes:** 11w / 10w; 5w / 6w. Matched synonym-predicate twin of `DF06a` holding targets fixed.

### DF06f (`snapping_under_bending` | `chalk_vs_copper_thin_rod_bend` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DF06b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Jude bends a thin rod of chalk sharply at the middle.
- **C2:** Jude bends a thin rod of copper sharply at the middle.
- **T1:** The rod does not stay joined.
- **T2:** The rod does not break apart.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `DF06b` with zero negation in contexts.

### DF06g (`snapping_under_bending` | `sticks_hard_candy_vs_leather_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DF06d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Bent sharply by hand, the tan stick is hard candy and the gray stick is leather.
- **C2:** Bent sharply by hand, the gray stick is hard candy and the tan stick is leather.
- **T1:** The gray stick stays joined together.
- **T2:** The tan stick stays joined together.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-polarity converse of `DF06d` querying the leather stick on identical contexts.

---

### Sub-scenario 2.3: `crushing_and_hammer_strikes` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Under direct hammer strikes, mallet blows, or heavy loads, thickness-matched brittle solids (`dry plaster`, `eggshell`, `slate`, `charcoal`) crack, crush, or crumble into fragments, whereas tough solids (`oak wood`, `rubber`, `brass`, `aluminum`) survive intact.*

### DF07a (`crushing_and_hammer_strikes` | `thick_plaster_vs_oak_tile_hammer` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Mina strikes a thick dry plaster tile with a hammer.
- **C2:** Mina strikes a thick oak wood tile with a hammer.
- **T1:** The tile cracks into fragments.
- **T2:** The tile stays whole.
- **Notes:** 10w / 10w; 5w / 4w. Thickness-matched hammer baseline contrasting brittle dry plaster vs tough oak wood; parent for `DF07e`.

### DF07b (`crushing_and_hammer_strikes` | `eggshell_vs_rubber_dictionary` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Omar sets a heavy dictionary down onto a scrap of eggshell.
- **C2:** Omar sets a heavy dictionary down onto a scrap of rubber.
- **T1:** The scrap crushes into shards.
- **T2:** The scrap survives intact.
- **Notes:** 11w / 11w; 5w / 4w. Crushing baseline contrasting fragile eggshell vs tough rubber with zero context negation; parent for `DF07f`.

### DF07c (`crushing_and_hammer_strikes` | `thick_slate_vs_brass_slab_mallet` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Caleb hits a thick slate slab hard with a mallet.
- **C2:** Caleb hits a thick brass slab hard with a mallet.
- **T1:** The slab splits into chunks.
- **T2:** The slab holds its whole form.
- **Notes:** 10w / 10w; 5w / 6w. Thickness-matched mallet contrast between brittle slate vs tough brass; parent for past-tense `DF07g`.

### DF07d (`crushing_and_hammer_strikes` | `blocks_charcoal_vs_aluminum_mallet_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Whacked with a mallet on a stump, the left block is charcoal and the right block is aluminum.
- **C2:** Whacked with a mallet on a stump, the right block is charcoal and the left block is aluminum.
- **T1:** The left block crumbles apart.
- **T2:** The right block crumbles apart.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting brittle charcoal vs tough aluminum blocks; parent for `DF07h`.

### DF07e (`crushing_and_hammer_strikes` | `thick_plaster_vs_oak_tile_hammer` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DF07a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Mina hits a thick dry plaster tile using a hammer.
- **C2:** Mina hits a thick oak wood tile using a hammer.
- **T1:** The tile cracks into fragments.
- **T2:** The tile stays whole.
- **Notes:** 10w / 10w; 5w / 4w. Matched synonym-predicate twin of `DF07a` holding targets fixed.

### DF07f (`crushing_and_hammer_strikes` | `eggshell_vs_rubber_dictionary` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DF07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Omar sets a heavy dictionary down onto a scrap of eggshell.
- **C2:** Omar sets a heavy dictionary down onto a scrap of rubber.
- **T1:** The scrap does not stay whole.
- **T2:** The scrap does not break apart.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `DF07b` with zero negation in contexts.

### DF07g (`crushing_and_hammer_strikes` | `thick_slate_vs_brass_slab_mallet` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=DF07c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Caleb hit a thick slate slab hard with a mallet.
- **C2:** Caleb hit a thick brass slab hard with a mallet.
- **T1:** The slab split into chunks.
- **T2:** The slab held its whole form.
- **Notes:** 10w / 10w; 5w / 6w. Matched past-tense twin of `DF07c`.

### DF07h (`crushing_and_hammer_strikes` | `blocks_charcoal_vs_aluminum_mallet_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DF07d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Whacked with a mallet on a stump, the left block is charcoal and the right block is aluminum.
- **C2:** Whacked with a mallet on a stump, the right block is charcoal and the left block is aluminum.
- **T1:** The right block remains intact.
- **T2:** The left block remains intact.
- **Notes:** 18w / 18w; 5w / 5w. Matched target-polarity converse of `DF07d` querying the aluminum block on identical contexts.

---

### Sub-scenario 2.4: `reverse_brittle_vs_tough_diagnosis` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether a dropped mug shatters, a stepped-on dome crushes, or a bent rod snaps reveals either the hidden material or whether an unnamed object is brittle vs tough.*

### DF08a (`reverse_brittle_vs_tough_diagnosis` | `mug_drop_ceramic_vs_steel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Knocked onto concrete from a shelf, a mug shatters into jagged shards.
- **C2:** Knocked onto concrete from a shelf, a mug clatters and stays whole.
- **T1:** The mug consists of ceramic.
- **T2:** The mug consists of steel.
- **Notes:** 12w / 12w; 5w / 5w. Reverse material diagnosis from concrete drop shattering vs surviving; parent for `DF08f`.

### DF08b (`reverse_brittle_vs_tough_diagnosis` | `dome_step_eggshell_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Stepped on along a path, a hollow dome crushes into sharp flakes.
- **C2:** Stepped on along a path, a hollow dome holds up without cracking.
- **T1:** The dome is eggshell.
- **T2:** The dome is hard plastic.
- **Notes:** 12w / 12w; 4w / 5w. Reverse material diagnosis from footstep crushing vs holding up; parent for past-tense `DF08g`.

### DF08c (`reverse_brittle_vs_tough_diagnosis` | `rod_bend_brittle_vs_tough_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Bent sharply at the middle by hand, a rod snaps into two halves.
- **C2:** Bent sharply at the middle by hand, a rod curves deeply and stays joined.
- **T1:** The rod is brittle.
- **T2:** The rod is tough.
- **Notes:** 13w / 14w; 4w / 4w. Anonymous-substance reverse diagnostic on brittle snapping vs tough bending.

### DF08d (`reverse_brittle_vs_tough_diagnosis` | `tiles_wrench_fracture_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Hit with a wrench, the brown tile shatters into shards while the gray tile stays whole.
- **C2:** Hit with a wrench, the gray tile shatters into shards while the brown tile stays whole.
- **T1:** The brown tile fractures easily.
- **T2:** The gray tile fractures easily.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `DF08e`.

### DF08e (`reverse_brittle_vs_tough_diagnosis` | `tiles_wrench_fracture_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=DF08d` | `matter_class=rigid_solid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Hit with a wrench, the gray tile stays whole while the brown tile shatters into shards.
- **C2:** Hit with a wrench, the brown tile stays whole while the gray tile shatters into shards.
- **T1:** The brown tile fractures easily.
- **T2:** The gray tile fractures easily.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `DF08d`, preserving every word while naming the surviving tile first.

### DF08f (`reverse_brittle_vs_tough_diagnosis` | `mug_drop_ceramic_vs_steel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=DF08a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Knocked onto concrete from a shelf, a mug shatters into jagged shards.
- **C2:** Knocked onto concrete from a shelf, a mug clatters and stays whole.
- **T1:** Ceramic forms the mug.
- **T2:** Steel forms the mug.
- **Notes:** 12w / 12w; 4w / 4w. Matched target-synonym twin of `DF08a` holding contexts fixed.

### DF08g (`reverse_brittle_vs_tough_diagnosis` | `dome_step_eggshell_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=DF08b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Stepped on along a path, a hollow dome crushed into sharp flakes.
- **C2:** Stepped on along a path, a hollow dome held up without cracking.
- **T1:** The dome was eggshell.
- **T2:** The dome was hard plastic.
- **Notes:** 12w / 12w; 4w / 5w. Matched past-tense twin of `DF08b`.

---

## Skill 3: `tear_and_pull_resistance_and_wet_weakening` (`DF09a–DF12g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests tensile tear resistance under hand tugging and carried loads across both paper and non-paper sheets (`tissue paper`, `aluminum foil`, `cheesecloth`, `felt`, `plastic wrap`, `paper towel`, `paper` vs. `leather`, `vinyl tarp`, `canvas`, `rubber`, `burlap`), plus moisture-induced mechanical weakening of soaked paper and cardboard.*

### Sub-scenario 3.1: `hand_tearing_sheets` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Bare-handed pulling rips fragile paper and non-paper sheets (`tissue paper`, `aluminum foil`, `cheesecloth`, `felt`), whereas tough sheets (`leather`, `vinyl tarp`, `canvas`, `rubber`) hold whole without tearing.*

### DF09a (`hand_tearing_sheets` | `tissue_paper_vs_leather_tug` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nadia tugs opposite edges of a tissue paper sheet.
- **C2:** Nadia tugs opposite edges of a leather sheet.
- **T1:** The sheet rips apart.
- **T2:** The sheet stays whole.
- **Notes:** 9w / 8w; 4w / 4w. Bare-hand tear baseline contrasting tissue paper vs leather; parent for passive `DF09f`.

### DF09b (`hand_tearing_sheets` | `aluminum_foil_vs_vinyl_tarp_pull` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Devon pulls opposite sides of an aluminum foil ribbon apart by hand.
- **C2:** Devon pulls opposite sides of a vinyl tarp ribbon apart by hand.
- **T1:** The ribbon tears down the middle.
- **T2:** The ribbon holds intact under tension.
- **Notes:** 12w / 12w; 6w / 6w. Non-paper tear contrast between aluminum foil vs tough vinyl tarp; parent for `DF09g`.

### DF09c (`hand_tearing_sheets` | `cheesecloth_vs_canvas_snag` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Kira yanks a snagged corner of cheesecloth off a thorn branch.
- **C2:** Kira yanks a snagged corner of canvas off a thorn branch.
- **T1:** The fabric shreds along the snag.
- **T2:** The fabric endures the pull intact.
- **Notes:** 11w / 11w; 6w / 6w. Outdoor snag contrast between loose cheesecloth vs tightly woven canvas.

### DF09d (`hand_tearing_sheets` | `swatches_felt_vs_rubber_pull_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Pulled apart firmly by hand, the left swatch is felt and the right swatch is rubber.
- **C2:** Pulled apart firmly by hand, the right swatch is felt and the left swatch is rubber.
- **T1:** The left swatch pulls apart.
- **T2:** The right swatch pulls apart.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting unwoven felt vs tough rubber; parent for `DF09e`.

### DF09e (`hand_tearing_sheets` | `swatches_felt_vs_rubber_pull_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=DF09d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Pulled apart firmly by hand, the right swatch is rubber and the left swatch is felt.
- **C2:** Pulled apart firmly by hand, the left swatch is rubber and the right swatch is felt.
- **T1:** The left swatch pulls apart.
- **T2:** The right swatch pulls apart.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `DF09d`, preserving every word while naming rubber first.

### DF09f (`hand_tearing_sheets` | `tissue_paper_vs_leather_tug` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=DF09a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Opposite edges of a tissue paper sheet are tugged by Nadia.
- **C2:** Opposite edges of a leather sheet are tugged by Nadia.
- **T1:** The sheet rips apart.
- **T2:** The sheet stays whole.
- **Notes:** 11w / 10w; 4w / 4w. Matched passive-voice twin of `DF09a` holding targets fixed.

### DF09g (`hand_tearing_sheets` | `aluminum_foil_vs_vinyl_tarp_pull` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=DF09b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Devon pulls opposite sides of an aluminum foil ribbon apart by hand.
- **C2:** Devon pulls opposite sides of a vinyl tarp ribbon apart by hand.
- **T1:** The ribbon splits into two halves.
- **T2:** The ribbon remains intact under strain.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym twin of `DF09b` holding contexts fixed.

---

### Sub-scenario 3.2: `carrying_loads_without_ripping` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Lifting or hoisting heavy loads splits slings, pouches, and totes made of weak sheets (`aluminum foil`, `plastic wrap`, `tissue paper`, `paper towel`), whereas tough fabrics and sheets (`canvas`, `burlap`, `leather`, `vinyl tarp`) bear the weight intact.*

### DF10a (`carrying_loads_without_ripping` | `foil_vs_canvas_books_sling` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Hugo lifts a sling of heavy books wrapped in aluminum foil.
- **C2:** Hugo lifts a sling of heavy books wrapped in canvas.
- **T1:** The sling splits under the weight.
- **T2:** The sling holds under the weight.
- **Notes:** 11w / 10w; 6w / 6w. Transit load-bearing baseline contrasting fragile aluminum foil vs tough canvas; parent for `DF10e`.

### DF10b (`carrying_loads_without_ripping` | `plastic_wrap_vs_burlap_firewood` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Priya hoists a bundle of firewood inside a pouch of plastic wrap.
- **C2:** Priya hoists a bundle of firewood inside a pouch of burlap.
- **T1:** The pouch tears open midair.
- **T2:** The pouch bears the load safely.
- **Notes:** 12w / 11w; 5w / 6w. Non-paper load-bearing contrast between thin plastic wrap vs burlap with zero context negation; parent for `DF10f`.

### DF10c (`carrying_loads_without_ripping` | `tissue_paper_vs_leather_wrenches` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Zoe carries heavy wrenches inside a tote made of tissue paper.
- **C2:** Zoe carries heavy wrenches inside a tote made of leather.
- **T1:** The bottom gives way at once.
- **T2:** The bottom stays firm underneath.
- **Notes:** 11w / 10w; 6w / 5w. Workshop tool-tote contrast between fragile tissue paper vs tough leather.

### DF10d (`carrying_loads_without_ripping` | `sheets_towel_vs_tarp_stones_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Hauling stones across a yard, the front sheet is paper towel and the back sheet is vinyl tarp.
- **C2:** Hauling stones across a yard, the back sheet is paper towel and the front sheet is vinyl tarp.
- **T1:** The front sheet rips open.
- **T2:** The back sheet rips open.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) contrasting paper towel vs vinyl tarp under stone weight; parent for `DF10g`.

### DF10e (`carrying_loads_without_ripping` | `foil_vs_canvas_books_sling` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DF10a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Hugo hoists a sling of heavy books bound in aluminum foil.
- **C2:** Hugo hoists a sling of heavy books bound in canvas.
- **T1:** The sling splits under the weight.
- **T2:** The sling holds under the weight.
- **Notes:** 11w / 10w; 6w / 6w. Matched synonym-predicate twin of `DF10a` holding targets fixed.

### DF10f (`carrying_loads_without_ripping` | `plastic_wrap_vs_burlap_firewood` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DF10b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Priya hoists a bundle of firewood inside a pouch of plastic wrap.
- **C2:** Priya hoists a bundle of firewood inside a pouch of burlap.
- **T1:** The pouch does not carry the bundle.
- **T2:** The pouch does not tear open.
- **Notes:** 12w / 11w; 7w / 6w. Matched negated-target twin of `DF10b` with zero negation in contexts.

### DF10g (`carrying_loads_without_ripping` | `sheets_towel_vs_tarp_stones_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DF10d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Hauling stones across a yard, the front sheet is paper towel and the back sheet is vinyl tarp.
- **C2:** Hauling stones across a yard, the back sheet is paper towel and the front sheet is vinyl tarp.
- **T1:** The back sheet keeps the stones aloft.
- **T2:** The front sheet keeps the stones aloft.
- **Notes:** 18w / 18w; 7w / 7w. Matched target-polarity converse of `DF10d` querying the vinyl tarp sheet on identical contexts.

---

### Sub-scenario 3.3: `wet_weakening_of_paper_and_cardboard` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Soaking in water drastically weakens paper, cardboard, and paper towels so they rip or collapse under light loads, whereas soaked hard plastic and cotton cloth—or dry paper and cardboard—retain their structural strength.*

### DF11a (`wet_weakening_of_paper_and_cardboard` | `soaked_cardboard_vs_plastic_crate` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left soaked in rain, a cardboard crate is lifted full of canned soup.
- **C2:** Left soaked in rain, a hard plastic crate is lifted full of canned soup.
- **T1:** The soaked crate gives way.
- **T2:** The soaked crate holds firm.
- **Notes:** 13w / 14w; 5w / 5w. Wet-weakening baseline contrasting soaked cardboard vs soaked hard plastic crate; parent for `DF11e`.

### DF11b (`wet_weakening_of_paper_and_cardboard` | `dry_vs_soaked_paper_bag_apples` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Jude picks up a dry paper bag packed with apples.
- **C2:** Jude picks up a soaked paper bag packed with apples.
- **T1:** The bag carries the apples safely.
- **T2:** The bag rips open underneath.
- **Notes:** 10w / 10w; 6w / 5w. Same-material wet-weakening contrast between dry vs soaked paper bag with zero context negation; parent for `DF11f`.

### DF11c (`wet_weakening_of_paper_and_cardboard` | `soaked_towel_vs_cotton_twist` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Mina twists a soaked square of paper towel between both hands.
- **C2:** Mina twists a soaked square of cotton cloth between both hands.
- **T1:** The square shreds into pieces.
- **T2:** The square stays whole throughout.
- **Notes:** 11w / 11w; 5w / 5w. Household wringing contrast between soaked paper towel vs soaked cotton cloth; parent for past-tense `DF11g`.

### DF11d (`wet_weakening_of_paper_and_cardboard` | `boxes_dry_vs_soaked_cardboard_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Loaded with books on a porch, the left cardboard box is dry and the right cardboard box is soaked.
- **C2:** Loaded with books on a porch, the right cardboard box is dry and the left cardboard box is soaked.
- **T1:** The right box collapses under load.
- **T2:** The left box collapses under load.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting dry vs soaked cardboard boxes; parent for `DF11h`.

### DF11e (`wet_weakening_of_paper_and_cardboard` | `soaked_cardboard_vs_plastic_crate` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DF11a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Drenched by rain, a cardboard crate gets raised full of canned soup.
- **C2:** Drenched by rain, a hard plastic crate gets raised full of canned soup.
- **T1:** The soaked crate gives way.
- **T2:** The soaked crate holds firm.
- **Notes:** 12w / 13w; 5w / 5w. Matched synonym-predicate twin of `DF11a` holding targets fixed.

### DF11f (`wet_weakening_of_paper_and_cardboard` | `dry_vs_soaked_paper_bag_apples` | `state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DF11b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Jude picks up a dry paper bag packed with apples.
- **C2:** Jude picks up a soaked paper bag packed with apples.
- **T1:** The bag does not tear apart.
- **T2:** The bag does not support the apples.
- **Notes:** 10w / 10w; 6w / 7w. Matched negated-target twin of `DF11b` with zero negation in contexts.

### DF11g (`wet_weakening_of_paper_and_cardboard` | `soaked_towel_vs_cotton_twist` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=DF11c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Mina twisted a soaked square of paper towel between both hands.
- **C2:** Mina twisted a soaked square of cotton cloth between both hands.
- **T1:** The square shredded into pieces.
- **T2:** The square stayed whole throughout.
- **Notes:** 11w / 11w; 5w / 5w. Matched past-tense twin of `DF11c`.

### DF11h (`wet_weakening_of_paper_and_cardboard` | `boxes_dry_vs_soaked_cardboard_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DF11d` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Loaded with books on a porch, the left cardboard box is dry and the right cardboard box is soaked.
- **C2:** Loaded with books on a porch, the right cardboard box is dry and the left cardboard box is soaked.
- **T1:** The left box supports the books.
- **T2:** The right box supports the books.
- **Notes:** 19w / 19w; 6w / 6w. Matched target-polarity converse of `DF11d` querying the dry cardboard box on identical contexts.

---

### Sub-scenario 3.4: `reverse_tear_strength_diagnosis` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether a sheet rips by hand, a loaded sling splits, or a rain-soaked crate gives way reveals either the hidden material or whether an unnamed material tears easily or weakens when wet.*

### DF12a (`reverse_tear_strength_diagnosis` | `sheet_tug_tissue_vs_leather_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tugged from opposite edges by hand, a sheet rips straight down the middle.
- **C2:** Tugged from opposite edges by hand, a sheet stays whole under the pull.
- **T1:** The sheet consists of tissue paper.
- **T2:** The sheet consists of leather.
- **Notes:** 13w / 13w; 6w / 5w. Reverse material diagnosis from hand-tearing vs holding whole; parent for `DF12f`.

### DF12b (`reverse_tear_strength_diagnosis` | `crate_rain_cardboard_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Loaded with groceries after a rainstorm, a crate sags and splits along its base.
- **C2:** Loaded with groceries after a rainstorm, a crate stays rigid and holds firm.
- **T1:** The crate uses cardboard.
- **T2:** The crate uses hard plastic.
- **Notes:** 14w / 13w; 4w / 5w. Reverse material diagnosis from rain-soaked collapse vs holding firm; parent for past-tense `DF12g`.

### DF12c (`reverse_tear_strength_diagnosis` | `sling_tools_tear_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Filled with heavy tools and raised, a sling splits right down its middle.
- **C2:** Filled with heavy tools and raised, a sling carries the full load intact.
- **T1:** The sling tears easily.
- **T2:** The sling resists tearing.
- **Notes:** 13w / 13w; 4w / 4w. Anonymous-substance reverse diagnostic on tear-prone vs tear-resistant sling.

### DF12d (`reverse_tear_strength_diagnosis` | `bags_wet_weakening_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=flexible_solid` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Drenched in rain with fruit inside, the left bag rips open while the right bag holds firm.
- **C2:** Drenched in rain with fruit inside, the right bag rips open while the left bag holds firm.
- **T1:** The left bag weakens when wet.
- **T2:** The right bag weakens when wet.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) anonymous reverse diagnostic on wet weakening; parent for `DF12e`.

### DF12e (`reverse_tear_strength_diagnosis` | `bags_wet_weakening_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=DF12d` | `matter_class=flexible_solid` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Drenched in rain with fruit inside, the right bag holds firm while the left bag rips open.
- **C2:** Drenched in rain with fruit inside, the left bag holds firm while the right bag rips open.
- **T1:** The left bag weakens when wet.
- **T2:** The right bag weakens when wet.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `DF12d`, preserving every word while naming the stronger wet bag first.

### DF12f (`reverse_tear_strength_diagnosis` | `sheet_tug_tissue_vs_leather_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=DF12a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tugged from opposite edges by hand, a sheet rips straight down the middle.
- **C2:** Tugged from opposite edges by hand, a sheet stays whole under the pull.
- **T1:** Tissue paper forms the sheet.
- **T2:** Leather forms the sheet.
- **Notes:** 13w / 13w; 5w / 4w. Matched target-synonym twin of `DF12a` holding contexts fixed.

### DF12g (`reverse_tear_strength_diagnosis` | `crate_rain_cardboard_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=DF12b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Loaded with groceries after a rainstorm, a crate sagged and split along its base.
- **C2:** Loaded with groceries after a rainstorm, a crate stayed rigid and held firm.
- **T1:** The crate used cardboard.
- **T2:** The crate used hard plastic.
- **Notes:** 14w / 13w; 4w / 5w. Matched past-tense twin of `DF12b`.

---

## Skill 4: `deformability_and_fracture_dissociation` (`DF13a–DF16h`, 4 sub-scenarios, 31 pairs, 2 grids)

*Plain definition: Decouples deformability, fracture, and tear resistance from misleading surface cues—hard/heavy rigidity vs. shatterproof survival, thin flexible sheets vs. tear-prone thick sheets, metal cues vs. foil tearing and ductile bending, and dry rigidity vs. rain-soaked collapse—with two strict 2×2 `cue_alignment × mention_order` grids (`DF13`, `DF16`).*

### Sub-scenario 4.1: `hard_and_rigid_vs_shatterproof` (8 pairs: 4 core + 4 ctrl; Grid `DF13`)
*Plain goal: Decouples hardness, weight, and rigidity from impact survival—heavy rigid brittle solids (`ceramic`, `glass`, `slate`) shatter when dropped onto concrete, whereas light/soft tough solids (`rubber`, `silicone`, `hard plastic`) stay intact without bouncing mentions.*

### DF13a (`hard_and_rigid_vs_shatterproof` | `drop_shatter_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=DF13b` | `grid=DF13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dropped onto concrete, the left piece is thin eggshell and the right piece is heavy steel.
- **C2:** Dropped onto concrete, the right piece is thin eggshell and the left piece is heavy steel.
- **T1:** The left piece shatters on impact.
- **T2:** The right piece shatters on impact.
- **Notes:** 16w / 16w; 6w / 6w. Grid `DF13` aligned cell (`thin` aligns with shattering, `heavy` with surviving), correct entity first; parent for `DF13e`.

### DF13b (`hard_and_rigid_vs_shatterproof` | `drop_shatter_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=DF13a` | `grid=DF13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Dropped onto concrete, the left piece is heavy ceramic and the right piece is light rubber.
- **C2:** Dropped onto concrete, the right piece is heavy ceramic and the left piece is light rubber.
- **T1:** The left piece shatters on impact.
- **T2:** The right piece shatters on impact.
- **Notes:** 16w / 16w; 6w / 6w. Grid `DF13` conflicting cell (`heavy` conflicts with shattering, `light` with surviving), correct entity first; parent for `DF13f`.

### DF13c (`hard_and_rigid_vs_shatterproof` | `hard_glass_vs_soft_silicone_cup` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Caleb knocks a hard glass cup off a counter onto concrete.
- **C2:** Caleb knocks a soft silicone cup off a counter onto concrete.
- **T1:** The cup breaks into shards.
- **T2:** The cup stays in one piece.
- **Notes:** 11w / 11w; 5w / 6w. Single-entity conflicting dissociation contrasting hard glass vs soft silicone cup; parent for passive `DF13g`.

### DF13d (`hard_and_rigid_vs_shatterproof` | `heavy_slate_vs_light_plastic_plate` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A heavy slate plate falls off a picnic bench onto concrete.
- **C2:** A light hard plastic plate falls off a picnic bench onto concrete.
- **T1:** The plate splits into fragments.
- **T2:** The plate remains whole.
- **Notes:** 11w / 12w; 5w / 4w. Single-entity conflicting dissociation contrasting heavy slate vs light hard plastic plate; parent for `DF13h`.

### DF13e (`hard_and_rigid_vs_shatterproof` | `drop_shatter_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=DF13a` | `grid=DF13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dropped onto concrete, the right piece is heavy steel and the left piece is thin eggshell.
- **C2:** Dropped onto concrete, the left piece is heavy steel and the right piece is thin eggshell.
- **T1:** The left piece shatters on impact.
- **T2:** The right piece shatters on impact.
- **Notes:** 16w / 16w; 6w / 6w. Grid `DF13` aligned mention-order twin of `DF13a`, preserving every word while naming thin eggshell second.

### DF13f (`hard_and_rigid_vs_shatterproof` | `drop_shatter_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=DF13b` | `grid=DF13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Dropped onto concrete, the right piece is light rubber and the left piece is heavy ceramic.
- **C2:** Dropped onto concrete, the left piece is light rubber and the right piece is heavy ceramic.
- **T1:** The left piece shatters on impact.
- **T2:** The right piece shatters on impact.
- **Notes:** 16w / 16w; 6w / 6w. Grid `DF13` conflicting mention-order twin of `DF13b`, preserving every word while naming heavy ceramic second.

### DF13g (`hard_and_rigid_vs_shatterproof` | `hard_glass_vs_soft_silicone_cup` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=DF13c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A hard glass cup is knocked off a counter onto concrete by Caleb.
- **C2:** A soft silicone cup is knocked off a counter onto concrete by Caleb.
- **T1:** The cup breaks into shards.
- **T2:** The cup stays in one piece.
- **Notes:** 13w / 13w; 5w / 6w. Matched passive-voice twin of `DF13c` holding targets fixed.

### DF13h (`hard_and_rigid_vs_shatterproof` | `heavy_slate_vs_light_plastic_plate` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=DF13d` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A heavy slate plate tumbles off a picnic bench onto concrete.
- **C2:** A light hard plastic plate tumbles off a picnic bench onto concrete.
- **T1:** The plate splits into fragments.
- **T2:** The plate remains whole.
- **Notes:** 11w / 12w; 5w / 4w. Matched synonym-predicate twin of `DF13d` holding targets fixed.

---

### Sub-scenario 4.2: `thin_flexible_sheet_vs_easy_to_tear` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Decouples sheet thickness from tear strength—thin tough sheets (`thin leather`, `thin vinyl tarp`, `thin rubber`, `thin canvas`) hold intact under tension and weight, whereas thicker fragile sheets (`thick felt`, `thick paper towel`, `thick cheesecloth`, `thick tissue paper`) rip or pull apart.*

### DF14a (`thin_flexible_sheet_vs_easy_to_tear` | `thin_leather_vs_thick_felt_tug` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nadia tugs opposite edges of a thin leather patch.
- **C2:** Nadia tugs opposite edges of a thick felt patch.
- **T1:** The patch holds whole.
- **T2:** The patch pulls apart.
- **Notes:** 9w / 9w; 4w / 4w. Thickness-vs-tear dissociation contrasting thin leather vs thick felt; parent for `DF14e`.

### DF14b (`thin_flexible_sheet_vs_easy_to_tear` | `thin_tarp_vs_thick_towel_wrenches` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Devon hoists heavy wrenches in a sling of thin vinyl tarp.
- **C2:** Devon hoists heavy wrenches in a sling of thick paper towel.
- **T1:** The sling supports the weight.
- **T2:** The sling rips open underneath.
- **Notes:** 11w / 11w; 5w / 5w. Load-bearing thickness dissociation contrasting thin vinyl tarp vs thick paper towel with zero context negation; parent for `DF14f`.

### DF14c (`thin_flexible_sheet_vs_easy_to_tear` | `thin_rubber_vs_thick_cheesecloth_hook` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ines yanks a thin rubber flap off a fence hook.
- **C2:** Ines yanks a thick cheesecloth flap off a fence hook.
- **T1:** The flap survives the tug intact.
- **T2:** The flap shreds across the hook.
- **Notes:** 10w / 10w; 6w / 6w. Snag-pull dissociation contrasting thin rubber vs thick cheesecloth; parent for past-tense `DF14h`.

### DF14d (`thin_flexible_sheet_vs_easy_to_tear` | `pouches_thin_canvas_vs_thick_tissue_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Carrying oranges from a stand, the front pouch is thin canvas and the back pouch is thick tissue paper.
- **C2:** Carrying oranges from a stand, the back pouch is thin canvas and the front pouch is thick tissue paper.
- **T1:** The back pouch splits open.
- **T2:** The front pouch splits open.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) contrasting thin canvas vs thick tissue paper pouches; parent for `DF14g`.

### DF14e (`thin_flexible_sheet_vs_easy_to_tear` | `thin_leather_vs_thick_felt_tug` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=DF14a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nadia tugs opposite edges of a thin leather patch.
- **C2:** Nadia tugs opposite edges of a thick felt patch.
- **T1:** The patch stays intact.
- **T2:** The patch tears in two.
- **Notes:** 9w / 9w; 4w / 5w. Matched target-synonym twin of `DF14a` holding contexts fixed.

### DF14f (`thin_flexible_sheet_vs_easy_to_tear` | `thin_tarp_vs_thick_towel_wrenches` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=DF14b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Devon hoists heavy wrenches in a sling of thin vinyl tarp.
- **C2:** Devon hoists heavy wrenches in a sling of thick paper towel.
- **T1:** The sling does not tear apart.
- **T2:** The sling does not carry the weight.
- **Notes:** 11w / 11w; 6w / 7w. Matched negated-target twin of `DF14b` with zero negation in contexts.

### DF14g (`thin_flexible_sheet_vs_easy_to_tear` | `pouches_thin_canvas_vs_thick_tissue_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=DF14d` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Carrying oranges from a stand, the front pouch is thin canvas and the back pouch is thick tissue paper.
- **C2:** Carrying oranges from a stand, the back pouch is thin canvas and the front pouch is thick tissue paper.
- **T1:** The front pouch keeps the oranges safe.
- **T2:** The back pouch keeps the oranges safe.
- **Notes:** 19w / 19w; 7w / 7w. Matched target-polarity converse of `DF14d` querying the thin canvas pouch on identical contexts.

### DF14h (`thin_flexible_sheet_vs_easy_to_tear` | `thin_rubber_vs_thick_cheesecloth_hook` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=DF14c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ines yanked a thin rubber flap off a fence hook.
- **C2:** Ines yanked a thick cheesecloth flap off a fence hook.
- **T1:** The flap survived the tug intact.
- **T2:** The flap shredded across the hook.
- **Notes:** 10w / 10w; 6w / 6w. Matched past-tense twin of `DF14c`.

---

### Sub-scenario 4.3: `metal_cue_vs_tearing_and_yielding` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Overcomes the `"metal = tear-proof or snapping"` cue—thin metal `aluminum foil` rips apart by hand while soft `rubber`, `canvas`, and `leather` hold whole, and slender metal `copper` bends intact while rigid `chalk` snaps.*

### DF15a (`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_rubber_tug` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Hugo tugs opposite ends of a metal aluminum foil band.
- **C2:** Hugo tugs opposite ends of a soft rubber band.
- **T1:** The band tears in two.
- **T2:** The band stays intact.
- **Notes:** 10w / 9w; 5w / 4w. Metal-cue tear dissociation contrasting metal aluminum foil vs soft rubber; parent for `DF15e`.

### DF15b (`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_canvas_books` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Priya picks up heavy books bundled inside metal aluminum foil.
- **C2:** Priya picks up heavy books bundled inside soft canvas.
- **T1:** The bundle splits apart.
- **T2:** The bundle holds the books.
- **Notes:** 10w / 9w; 4w / 5w. Metal-cue load dissociation contrasting aluminum foil vs soft canvas with zero context negation; parent for `DF15f`.

### DF15c (`metal_cue_vs_tearing_and_yielding` | `metal_copper_vs_rigid_chalk_bend` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Jude bends a slender metal copper rod sharply between both hands.
- **C2:** Jude bends a slender rigid chalk rod sharply between both hands.
- **T1:** The rod curves in one piece.
- **T2:** The rod snaps into halves.
- **Notes:** 11w / 11w; 6w / 5w. Ductile-metal vs brittle-mineral dissociation on matched slender rods; parent for past-tense `DF15g`.

### DF15d (`metal_cue_vs_tearing_and_yielding` | `ribbons_metal_foil_vs_soft_leather_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Yanked by hand, the left ribbon is metal aluminum foil and the right ribbon is soft leather.
- **C2:** Yanked by hand, the right ribbon is metal aluminum foil and the left ribbon is soft leather.
- **T1:** The left ribbon rips apart.
- **T2:** The right ribbon rips apart.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting metal aluminum foil vs soft leather ribbons.

### DF15e (`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_rubber_tug` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=DF15a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Hugo pulls opposite ends of a metal aluminum foil band.
- **C2:** Hugo pulls opposite ends of a soft rubber band.
- **T1:** The band tears in two.
- **T2:** The band stays intact.
- **Notes:** 10w / 9w; 5w / 4w. Matched synonym-predicate twin of `DF15a` holding targets fixed.

### DF15f (`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_canvas_books` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=DF15b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Priya picks up heavy books bundled inside metal aluminum foil.
- **C2:** Priya picks up heavy books bundled inside soft canvas.
- **T1:** The bundle does not bear the books.
- **T2:** The bundle does not rip open.
- **Notes:** 10w / 9w; 7w / 6w. Matched negated-target twin of `DF15b` with zero negation in contexts.

### DF15g (`metal_cue_vs_tearing_and_yielding` | `metal_copper_vs_rigid_chalk_bend` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=DF15c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Jude bent a slender metal copper rod sharply between both hands.
- **C2:** Jude bent a slender rigid chalk rod sharply between both hands.
- **T1:** The rod curved in one piece.
- **T2:** The rod snapped into halves.
- **Notes:** 11w / 11w; 6w / 5w. Matched past-tense twin of `DF15c`.

---

### Sub-scenario 4.4: `dry_strength_and_rigidity_vs_wet_collapse` (8 pairs: 4 core + 4 ctrl; Grid `DF16`)
*Plain goal: Decouples dry rigidity from wet load-bearing strength—when soaked in rain, stiff cardboard collapses under loads that soft canvas, limp vinyl tarp, and hard plastic still hold intact.*

### DF16a (`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=DF16b` | `grid=DF16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Soaked carrying cans, the left carrier is stiff hard plastic and the right carrier is flimsy tissue paper.
- **C2:** Soaked carrying cans, the right carrier is stiff hard plastic and the left carrier is flimsy tissue paper.
- **T1:** The left carrier holds the cans.
- **T2:** The right carrier holds the cans.
- **Notes:** 18w / 18w; 6w / 6w. Grid `DF16` aligned cell (`stiff` aligns with holding, `flimsy` with collapsing), correct entity first; parent for `DF16e`.

### DF16b (`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=DF16a` | `grid=DF16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaked carrying cans, the left carrier is soft canvas and the right carrier is stiff cardboard.
- **C2:** Soaked carrying cans, the right carrier is soft canvas and the left carrier is stiff cardboard.
- **T1:** The left carrier holds the cans.
- **T2:** The right carrier holds the cans.
- **Notes:** 16w / 16w; 6w / 6w. Grid `DF16` conflicting cell (`soft` conflicts with holding, `stiff` with collapsing when wet), correct entity first; parent for `DF16f`.

### DF16c (`dry_strength_and_rigidity_vs_wet_collapse` | `dry_held_cardboard_vs_plastic_soaked` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** After holding heavy books dry, a cardboard carton gets soaked in rain before Omar lifts it.
- **C2:** After holding heavy books dry, a hard plastic carton gets soaked in rain before Omar lifts it.
- **T1:** The carton gives way underneath.
- **T2:** The carton carries the books intact.
- **Notes:** 16w / 17w; 5w / 6w. Misleading dry-strength premise contrasting soaked cardboard vs soaked hard plastic carton; parent for `DF16g`.

### DF16d (`dry_strength_and_rigidity_vs_wet_collapse` | `holders_stiff_cardboard_vs_limp_tarp_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Drenched with firewood inside, the front holder is stiff cardboard and the back holder is limp vinyl tarp.
- **C2:** Drenched with firewood inside, the back holder is stiff cardboard and the front holder is limp vinyl tarp.
- **T1:** The front holder tears apart.
- **T2:** The back holder tears apart.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) contrasting drenched stiff cardboard vs limp vinyl tarp; parent for `DF16h`.

### DF16e (`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=DF16a` | `grid=DF16` | `row_factor=aligned` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Soaked carrying cans, the right carrier is flimsy tissue paper and the left carrier is stiff hard plastic.
- **C2:** Soaked carrying cans, the left carrier is flimsy tissue paper and the right carrier is stiff hard plastic.
- **T1:** The left carrier holds the cans.
- **T2:** The right carrier holds the cans.
- **Notes:** 18w / 18w; 6w / 6w. Grid `DF16` aligned mention-order twin of `DF16a`, preserving every word while naming stiff hard plastic second.

### DF16f (`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=DF16b` | `grid=DF16` | `row_factor=conflicting` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaked carrying cans, the right carrier is stiff cardboard and the left carrier is soft canvas.
- **C2:** Soaked carrying cans, the left carrier is stiff cardboard and the right carrier is soft canvas.
- **T1:** The left carrier holds the cans.
- **T2:** The right carrier holds the cans.
- **Notes:** 16w / 16w; 6w / 6w. Grid `DF16` conflicting mention-order twin of `DF16b`, preserving every word while naming soft canvas second.

### DF16g (`dry_strength_and_rigidity_vs_wet_collapse` | `dry_held_cardboard_vs_plastic_soaked` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=DF16c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** After holding heavy books dry, a cardboard carton gets soaked in rain before Omar lifts it.
- **C2:** After holding heavy books dry, a hard plastic carton gets soaked in rain before Omar lifts it.
- **T1:** The soaked carton collapses below.
- **T2:** The soaked carton bears the load.
- **Notes:** 16w / 17w; 5w / 6w. Matched target-synonym twin of `DF16c` holding contexts fixed.

### DF16h (`dry_strength_and_rigidity_vs_wet_collapse` | `holders_stiff_cardboard_vs_limp_tarp_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=DF16d` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Drenched with firewood inside, the front holder is stiff cardboard and the back holder is limp vinyl tarp.
- **C2:** Drenched with firewood inside, the back holder is stiff cardboard and the front holder is limp vinyl tarp.
- **T1:** The back holder stays firm.
- **T2:** The front holder stays firm.
- **Notes:** 18w / 18w; 5w / 5w. Matched target-polarity converse of `DF16d` querying the limp vinyl tarp holder on identical contexts.
