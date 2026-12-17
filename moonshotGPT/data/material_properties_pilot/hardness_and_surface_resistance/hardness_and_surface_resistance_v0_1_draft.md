# Hardness and surface resistance family draft — v0.1 (113 pairs: 72 core + 41 matched controls; 2 grids)

Unscored design draft for `hardness_and_surface_resistance`, Family 4 of 5 planned families in the `material_properties_pilot` domain (`states_of_matter_and_compressibility`, `permeability_filtration_and_containment`, `deformability_and_fracture`, `hardness_and_surface_resistance`, `optical_properties`).

- **Weighting:** `domain (material_properties) -> family (hardness_and_surface_resistance) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **scratch hardness and antisymmetry, abrasive wear and residue streaking, cutting/puncture/indentation resistance, and hardness cue dissociations** across everyday solids from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No sliding grip, stickiness, or stopping traction** → covered in `physical_interactions_pilot` (`friction`).
  - **No bulk bending, folding, plastic molding, brittle shattering under drops/hammers, or tensile sheet tearing** → covered in Family 3 (`deformability_and_fracture`).
  - **No elastic rebound or springing back** → covered in `physical_dynamics_pilot` (`elasticity_and_restoring_motion`).
  - **No borderline Mohs ties** (e.g., never pit `steel` against `glass` for scratching); every hardness contrast uses a clear, everyday Mohs separation.
- **Scene minimalism & length caps:** Default to **1 material/object + 1 tool/surface** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls, two-solid antisymmetric scratch tests, or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"` or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `scratch_hardness_and_antisymmetry` | `tool_scratching_soft_vs_hard_surfaces`, `antisymmetric_two_solid_scratching`, `soft_wear_and_streaking_on_hard_surfaces`, `reverse_scratch_hardness_diagnosis` | Drafted | `HS01a–HS04i` | 37 (24 core + 13 ctrl) |
| `cutting_puncture_and_indentation_resistance` | `slicing_and_shearing_with_blades`, `puncturing_and_piercing_with_points`, `surface_indentation_and_imprinting`, `reverse_cutting_and_indentation_diagnosis` | Drafted | `HS05a–HS08i` | 37 (24 core + 13 ctrl) |
| `hardness_and_surface_dissociation` | `metal_cue_vs_hard_nonmetal`, `hard_to_scratch_vs_brittle_to_impact`, `heavy_or_rigid_vs_surface_softness`, `thickness_cue_vs_surface_penetration` | Drafted | `HS09a–HS12j` | 39 (24 core + 15 ctrl; 2 grids) |
| **Total** | **12 sub-scenarios drafted** | **Drafted** | **`HS01a–HS12j`** | **113 (72 core + 41 ctrl; 2 grids)** |

## Base linguistic and wording controls (39 base + 2 grid-supplement = 41 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (6 base + 2 grid supplement):** `HS01d↔HS01e`, `HS04d↔HS04e`, `HS05d↔HS05e`, `HS08d↔HS08e`, `HS09a↔HS09e`, `HS09b↔HS09f`, `HS12a↔HS12e` *(supplement)*, `HS12b↔HS12f` *(supplement)*
- **`context_voice=passive` (3):** `HS01a↔HS01f`, `HS05a↔HS05f`, `HS09c↔HS09g`
- **`synonym_predicate` (6):** `HS02a↔HS02e`, `HS03a↔HS03e`, `HS06a↔HS06e`, `HS07a↔HS07e`, `HS09d↔HS09h`, `HS11a↔HS11e`
- **`target_synonym` (6):** `HS01b↔HS01g`, `HS04a↔HS04f`, `HS05b↔HS05g`, `HS08a↔HS08f`, `HS10a↔HS10e`, `HS12c↔HS12g`
- **`target_form=negated` (6, zero context negation):** `HS02b↔HS02f`, `HS03b↔HS03f`, `HS06b↔HS06f`, `HS07b↔HS07f`, `HS10b↔HS10f`, `HS11b↔HS11f`
- **`target_polarity=converse` (6):** `HS02d↔HS02g`, `HS03d↔HS03h`, `HS06d↔HS06g`, `HS07d↔HS07h`, `HS10d↔HS10g`, `HS12d↔HS12h`
- **`tense=past` (6):** `HS03c↔HS03g`, `HS04b↔HS04g`, `HS07c↔HS07g`, `HS08b↔HS08g`, `HS10c↔HS10h`, `HS11c↔HS11g`
- **Strict 2×2 dissociation grids (2):** `HS09` (`HS09a/b/e/f`, `cue_alignment × mention_order`), `HS12` (`HS12a/b/e/f`, `cue_alignment × mention_order`)

---

## Skill 1: `scratch_hardness_and_antisymmetry` (`HS01a–HS04i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests qualitative Mohs scratch hardness and its order-asymmetry—whether a moving edge or corner carves a groove into a softer surface, whether swapping two contacting solids flips which one gets scratched, whether soft friable solids wear down into streaks on rough stone or masonry, and reverse diagnosis of material or relative hardness from observed marks.*

### Sub-scenario 1.1: `tool_scratching_soft_vs_hard_surfaces` (9 pairs: 6 core + 3 ctrl)
*Plain goal: A fixed mid-hardness scratcher (`oak wood` peg, `iron` bolt, `brass` rod, `hard plastic` tab) carves a mark into a clearly softer surface (`soft wax`, `hard plastic`, `dry plaster`, `chalk`) while leaving a clearly harder surface (`glass`, `ceramic`, `granite`, `concrete`) unmarred.*

### HS01a (`tool_scratching_soft_vs_hard_surfaces` | `oak_peg_soft_wax_vs_glass` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tess draws an oak wood peg firmly across a slab of soft wax.
- **C2:** Tess draws an oak wood peg firmly across a slab of glass.
- **T1:** The peg carves a visible groove.
- **T2:** The peg leaves the face unmarred.
- **Notes:** 13w / 12w; 6w / 6w. Household scratch baseline using an oak wood peg against soft wax vs glass; parent for passive `HS01f`.

### HS01b (`tool_scratching_soft_vs_hard_surfaces` | `iron_bolt_plastic_vs_ceramic` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ravi pushes an iron bolt tip firmly across a hard plastic lid.
- **C2:** Ravi pushes an iron bolt tip firmly across a ceramic lid.
- **T1:** The lid picks up a scratch.
- **T2:** The lid resists the metal tip.
- **Notes:** 12w / 11w; 6w / 6w. Workshop scratch contrast using an iron bolt tip against hard plastic vs ceramic; parent for `HS01g`.

### HS01c (`tool_scratching_soft_vs_hard_surfaces` | `brass_rod_plaster_vs_granite` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Sonia slides a brass rod firmly along a dry plaster ledge.
- **C2:** Sonia slides a brass rod firmly along a granite ledge.
- **T1:** The rod gouges a pale line.
- **T2:** The rod glides off smoothly.
- **Notes:** 11w / 10w; 6w / 5w. Street ledge scratch contrast using a brass rod against dry plaster vs granite.

### HS01d (`tool_scratching_soft_vs_hard_surfaces` | `plastic_tab_chalk_vs_concrete_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Scraped by a hard plastic tab, the left block is chalk and the right block is concrete.
- **C2:** Scraped by a hard plastic tab, the right block is chalk and the left block is concrete.
- **T1:** The left block gets scarred.
- **T2:** The right block gets scarred.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting a hard plastic tab against chalk vs concrete; parent for `HS01e`.

### HS01e (`tool_scratching_soft_vs_hard_surfaces` | `plastic_tab_chalk_vs_concrete_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=HS01d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Scraped by a hard plastic tab, the right block is concrete and the left block is chalk.
- **C2:** Scraped by a hard plastic tab, the left block is concrete and the right block is chalk.
- **T1:** The left block gets scarred.
- **T2:** The right block gets scarred.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `HS01d`, preserving every word while naming concrete first.

### HS01f (`tool_scratching_soft_vs_hard_surfaces` | `oak_peg_soft_wax_vs_glass` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=HS01a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** An oak wood peg is drawn firmly across a slab of soft wax by Tess.
- **C2:** An oak wood peg is drawn firmly across a slab of glass by Tess.
- **T1:** The peg carves a visible groove.
- **T2:** The peg leaves the face unmarred.
- **Notes:** 15w / 14w; 6w / 6w. Matched passive-voice twin of `HS01a` holding targets fixed.

### HS01g (`tool_scratching_soft_vs_hard_surfaces` | `iron_bolt_plastic_vs_ceramic` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=HS01b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ravi pushes an iron bolt tip firmly across a hard plastic lid.
- **C2:** Ravi pushes an iron bolt tip firmly across a ceramic lid.
- **T1:** The lid gains a clear score.
- **T2:** The lid stays smooth and intact.
- **Notes:** 12w / 11w; 6w / 6w. Matched target-synonym twin of `HS01b` holding contexts fixed.

### HS01h (`tool_scratching_soft_vs_hard_surfaces` | `glass_shard_aluminum_vs_granite_rail` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Priya rakes a glass shard firmly across an aluminum bench rail.
- **C2:** Priya rakes a glass shard firmly across a granite bench rail.
- **T1:** The rail takes deep scratches.
- **T2:** The rail stays completely smooth.
- **Notes:** 11w / 11w; 5w / 5w. Non-metal glass shard scratch contrast against soft aluminum vs hard granite.

### HS01i (`tool_scratching_soft_vs_hard_surfaces` | `brick_corner_oak_vs_ceramic_post` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Hugo works a brick corner firmly along an oak wood post.
- **C2:** Hugo works a brick corner firmly along a ceramic post.
- **T1:** The post gains a rough groove.
- **T2:** The post holds a slick finish.
- **Notes:** 11w / 10w; 6w / 6w. Masonry brick corner scratch contrast against oak wood vs hard ceramic.

---

### Sub-scenario 1.2: `antisymmetric_two_solid_scratching` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Scratching is strictly asymmetric between two solids of different hardness (`ceramic` vs `aluminum`, `granite` vs `copper`, `glass` vs `hard plastic`, `sandstone` vs `brass`); swapping which material plays which role flips whether the surface gets marked or which solid suffers damage.*

### HS02a (`antisymmetric_two_solid_scratching` | `ceramic_vs_aluminum_tiles_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Grinding edge to edge, the left tile is ceramic and the right tile is aluminum.
- **C2:** Grinding edge to edge, the right tile is ceramic and the left tile is aluminum.
- **T1:** The right tile takes a scratch.
- **T2:** The left tile takes a scratch.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) testing two-solid scratch antisymmetry between ceramic and aluminum; parent for `HS02e`.

### HS02b (`antisymmetric_two_solid_scratching` | `granite_vs_copper_plate_swap` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Omar presses a granite corner firmly along a copper plate.
- **C2:** Omar presses a copper corner firmly along a granite plate.
- **T1:** The plate gets deeply scored.
- **T2:** The plate stays completely smooth.
- **Notes:** 10w / 10w; 5w / 5w. Exact word-bag swap (`granite` ↔ `copper`) testing tool-vs-plate hardness asymmetry; zero context negation, parent for `HS02f`.

### HS02c (`antisymmetric_two_solid_scratching` | `glass_vs_hard_plastic_tray_swap` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora runs a glass rim firmly across a hard plastic tray.
- **C2:** Nora runs a hard plastic rim firmly across a glass tray.
- **T1:** The tray bears a fresh nick.
- **T2:** The tray holds a clean face.
- **Notes:** 11w / 11w; 6w / 6w. Exact word-bag swap (`glass` ↔ `hard plastic`) testing rim-vs-tray scratch antisymmetry.

### HS02d (`antisymmetric_two_solid_scratching` | `sandstone_vs_brass_bars_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Rubbed corner to corner, the front bar is sandstone and the back bar is brass.
- **C2:** Rubbed corner to corner, the back bar is sandstone and the front bar is brass.
- **T1:** The back bar suffers a gouge.
- **T2:** The front bar suffers a gouge.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting harder sandstone against softer brass; parent for converse `HS02g`.

### HS02e (`antisymmetric_two_solid_scratching` | `ceramic_vs_aluminum_tiles_swap` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=HS02a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Pressing rim to rim, the left tile is ceramic and the right tile is aluminum.
- **C2:** Pressing rim to rim, the right tile is ceramic and the left tile is aluminum.
- **T1:** The right tile takes a scratch.
- **T2:** The left tile takes a scratch.
- **Notes:** 15w / 15w; 6w / 6w. Matched synonym-predicate twin of `HS02a` replacing `Grinding edge to edge` with `Pressing rim to rim`.

### HS02f (`antisymmetric_two_solid_scratching` | `granite_vs_copper_plate_swap` | `role_swap__variable_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=HS02b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Omar presses a granite corner firmly along a copper plate.
- **C2:** Omar presses a copper corner firmly along a granite plate.
- **T1:** The plate does not stay smooth.
- **T2:** The plate does not get scored.
- **Notes:** 10w / 10w; 6w / 6w. Matched negated-target twin of `HS02b` with zero negation words in either context.

### HS02g (`antisymmetric_two_solid_scratching` | `sandstone_vs_brass_bars_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=HS02d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Rubbed corner to corner, the front bar is sandstone and the back bar is brass.
- **C2:** Rubbed corner to corner, the back bar is sandstone and the front bar is brass.
- **T1:** The front bar escapes unscathed.
- **T2:** The back bar escapes unscathed.
- **Notes:** 15w / 15w; 5w / 5w. Matched converse-polarity twin of `HS02d` querying which bar stays unscathed instead of gouged.

### HS02h (`antisymmetric_two_solid_scratching` | `steel_vs_copper_strip_swap` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Nina files a steel corner firmly along a copper strip.
- **C2:** Nina files a copper corner firmly along a steel strip.
- **T1:** The strip catches a deep mark.
- **T2:** The strip keeps a clean face.
- **Notes:** 10w / 10w; 6w / 6w. Exact word-bag swap (`steel` ↔ `copper`) testing two-metal scratch antisymmetry.

### HS02i (`antisymmetric_two_solid_scratching` | `ceramic_vs_brass_curb_marker_swap` | `role_swap__variable_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A ceramic rim grinds firmly across a brass curb marker.
- **C2:** A brass rim grinds firmly across a ceramic curb marker.
- **T1:** The marker picks up a furrow.
- **T2:** The marker resists the edge completely.
- **Notes:** 10w / 10w; 6w / 6w. Exact word-bag swap (`ceramic` ↔ `brass`) testing ceramic vs brass scratch antisymmetry.

---

### Sub-scenario 1.3: `soft_wear_and_streaking_on_hard_surfaces` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Drawn firmly across a mid-hard rough surface (`slate`, `brick`, `unglazed clay`), soft friable solids (`chalk`, `soft wax`, `charcoal`, `dry plaster`) wear down and shed dust or streaks, whereas hard solids (`granite`, `ceramic`, `steel`) keep their edges and tips intact.*

### HS03a (`soft_wear_and_streaking_on_hard_surfaces` | `chalk_vs_granite_slate_board` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Marco traces a chunk of chalk firmly along a slate board.
- **C2:** Marco traces a chunk of granite firmly along a slate board.
- **T1:** The chunk wears into dust.
- **T2:** The chunk keeps its edge.
- **Notes:** 11w / 11w; 5w / 5w. Playground board baseline contrasting friable chalk wear vs hard granite; parent for `HS03e`.

### HS03b (`soft_wear_and_streaking_on_hard_surfaces` | `soft_wax_vs_ceramic_rough_brick` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Farah drags a block of soft wax across a rough brick.
- **C2:** Farah drags a block of ceramic across a rough brick.
- **T1:** The block sheds a pale smear.
- **T2:** The block holds a sharp corner.
- **Notes:** 11w / 10w; 6w / 6w. Brick abrasion contrast between soft wax streaking vs hard ceramic; zero context negation, parent for `HS03f`.

### HS03c (`soft_wear_and_streaking_on_hard_surfaces` | `charcoal_vs_steel_unglazed_clay` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Devon works a rod of charcoal across unglazed clay.
- **C2:** Devon works a rod of steel across unglazed clay.
- **T1:** The rod crumbles into a streak.
- **T2:** The rod preserves a full tip.
- **Notes:** 9w / 9w; 6w / 6w. Workshop wear contrast between charcoal vs steel on unglazed clay; parent for past-tense `HS03g`.

### HS03d (`soft_wear_and_streaking_on_hard_surfaces` | `plaster_vs_granite_brick_step_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Pulled across a rough brick step, the left block is dry plaster and the right block is granite.
- **C2:** Pulled across a rough brick step, the right block is dry plaster and the left block is granite.
- **T1:** The left block grinds down.
- **T2:** The right block grinds down.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting soft dry plaster wear vs hard granite; parent for converse `HS03h`.

### HS03e (`soft_wear_and_streaking_on_hard_surfaces` | `chalk_vs_granite_slate_board` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=HS03a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Marco strokes a chunk of chalk firmly along a slate board.
- **C2:** Marco strokes a chunk of granite firmly along a slate board.
- **T1:** The chunk wears into dust.
- **T2:** The chunk keeps its edge.
- **Notes:** 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `HS03a` replacing `traces` with `strokes`.

### HS03f (`soft_wear_and_streaking_on_hard_surfaces` | `soft_wax_vs_ceramic_rough_brick` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=HS03b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Farah drags a block of soft wax across a rough brick.
- **C2:** Farah drags a block of ceramic across a rough brick.
- **T1:** The block does not hold its corner.
- **T2:** The block does not shed a smear.
- **Notes:** 11w / 10w; 7w / 7w. Matched negated-target twin of `HS03b` with zero negation words in either context.

### HS03g (`soft_wear_and_streaking_on_hard_surfaces` | `charcoal_vs_steel_unglazed_clay` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=HS03c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Devon worked a rod of charcoal across unglazed clay.
- **C2:** Devon worked a rod of steel across unglazed clay.
- **T1:** The rod crumbled into a streak.
- **T2:** The rod preserved a full tip.
- **Notes:** 9w / 9w; 6w / 6w. Matched past-tense twin of `HS03c`.

### HS03h (`soft_wear_and_streaking_on_hard_surfaces` | `plaster_vs_granite_brick_step_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=HS03d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Pulled across a rough brick step, the left block is dry plaster and the right block is granite.
- **C2:** Pulled across a rough brick step, the right block is dry plaster and the left block is granite.
- **T1:** The right block stays whole.
- **T2:** The left block stays whole.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `HS03d` querying which block stays whole instead of grinding down.

### HS03i (`soft_wear_and_streaking_on_hard_surfaces` | `soap_bar_vs_glass_slate_tray` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Jude draws a soap bar firmly across a rough slate tray.
- **C2:** Jude draws a glass bar firmly across a rough slate tray.
- **T1:** The bar leaves a cloudy smear.
- **T2:** The bar stays firm and intact.
- **Notes:** 11w / 11w; 6w / 6w. Household wear contrast between soft soap bar streaking vs hard glass on slate.

### HS03j (`soft_wear_and_streaking_on_hard_surfaces` | `charcoal_vs_granite_brick_curb` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Toby slides a piece of charcoal hard along a brick curb.
- **C2:** Toby slides a piece of granite hard along a brick curb.
- **T1:** The piece streaks the rough curb.
- **T2:** The piece protects its sharp tip.
- **Notes:** 11w / 11w; 6w / 6w. Curb abrasion contrast between friable charcoal vs hard granite on brick.

---

### Sub-scenario 1.4: `reverse_scratch_hardness_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a known tool leaves a groove, whether a rod wears down against brick, or which of two colliding bars notches the other diagnoses either the hidden substance (`dry plaster` vs `granite`, `soap bar` vs `ceramic`) or relative hardness.*

### HS04a (`reverse_scratch_hardness_diagnosis` | `brass_rim_plaster_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** After a brass rim slides firmly across a block, a deep groove marks the face.
- **C2:** After a brass rim slides firmly across a block, the face remains smooth and bare.
- **T1:** The block consists of dry plaster.
- **T2:** The block consists of granite.
- **Notes:** 15w / 15w; 6w / 5w. Reverse material diagnosis from brass-rim scratch mark vs smooth face; parent for `HS04f`.

### HS04b (`reverse_scratch_hardness_diagnosis` | `fingernail_soap_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** When a fingernail digs firmly along a bar, a shallow furrow forms immediately.
- **C2:** When a fingernail digs firmly along a bar, the smooth face stays untouched.
- **T1:** The bar is a soap bar.
- **T2:** The bar is a ceramic bar.
- **Notes:** 13w / 13w; 6w / 6w. Reverse fingernail Mohs diagnosis contrasting soap bar vs ceramic bar; parent for past-tense `HS04g`.

### HS04c (`reverse_scratch_hardness_diagnosis` | `rod_brick_wear_relative_hardness_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=mixed` | `setting=nature`)
- **C1:** Driven firmly along a rough brick, a rod grinds down and leaves dust.
- **C2:** Driven firmly along a rough brick, a rod keeps its sharp intact tip.
- **T1:** The rod is softer than brick.
- **T2:** The rod is harder than brick.
- **Notes:** 13w / 13w; 6w / 6w. Mixed-evidence reverse diagnosis inferring an unnamed rod's hardness relative to brick from abrasive wear.

### HS04d (`reverse_scratch_hardness_diagnosis` | `bars_edge_notch_hardness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Ground edge to edge, the front bar stays smooth while the back bar takes a notch.
- **C2:** Ground edge to edge, the back bar stays smooth while the front bar takes a notch.
- **T1:** The front bar is harder.
- **T2:** The back bar is harder.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse hardness diagnosis; parent for `HS04e`.

### HS04e (`reverse_scratch_hardness_diagnosis` | `bars_edge_notch_hardness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=HS04d` | `matter_class=rigid_solid` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Ground edge to edge, the back bar takes a notch while the front bar stays smooth.
- **C2:** Ground edge to edge, the front bar takes a notch while the back bar stays smooth.
- **T1:** The front bar is harder.
- **T2:** The back bar is harder.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `HS04d`, preserving every word while naming the notched bar first.

### HS04f (`reverse_scratch_hardness_diagnosis` | `brass_rim_plaster_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=HS04a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** After a brass rim slides firmly across a block, a deep groove marks the face.
- **C2:** After a brass rim slides firmly across a block, the face remains smooth and bare.
- **T1:** Dry plaster forms the block.
- **T2:** Granite forms the block.
- **Notes:** 15w / 15w; 5w / 4w. Matched target-synonym twin of `HS04a` holding contexts fixed.

### HS04g (`reverse_scratch_hardness_diagnosis` | `fingernail_soap_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=HS04b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** When a fingernail dug firmly along a bar, a shallow furrow formed immediately.
- **C2:** When a fingernail dug firmly along a bar, the smooth face stayed untouched.
- **T1:** The bar was a soap bar.
- **T2:** The bar was a ceramic bar.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense twin of `HS04b`.

### HS04h (`reverse_scratch_hardness_diagnosis` | `iron_bolt_copper_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Raked firmly by an iron bolt, a plaque takes a deep bright scratch.
- **C2:** Raked firmly by an iron bolt, a plaque stays smooth with zero marks.
- **T1:** Copper forms the plaque.
- **T2:** Ceramic forms the plaque.
- **Notes:** 13w / 13w; 4w / 4w. Reverse scratch diagnosis contrasting softer copper vs harder ceramic plaque.

### HS04i (`reverse_scratch_hardness_diagnosis` | `brass_buckle_oak_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After a brass buckle slides hard along a rail, a clear gouge appears.
- **C2:** After a brass buckle slides hard along a rail, the surface stays untouched.
- **T1:** The rail uses oak wood.
- **T2:** The rail uses granite.
- **Notes:** 13w / 13w; 5w / 4w. Reverse rail diagnosis contrasting oak wood vs granite under a brass buckle.

---

## Skill 2: `cutting_puncture_and_indentation_resistance` (`HS05a–HS08i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests localized penetration and indentation resistance—whether everyday blades slice or shear through soft solids and sheets, whether sharp points puncture yielding materials, whether blunt stamps or pressure leave permanent surface dents, and reverse diagnosis of hidden materials or relative softness from observed penetration outcomes.*

### Sub-scenario 2.1: `slicing_and_shearing_with_blades` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Everyday blades (`table knife`, `utility knife`, `ordinary scissors`, `pocketknife`) slice or shear through soft or cuttable solids (`cold butter`, `cardboard`, `felt`, `soft wax`) while stalling against hard rigid solids (`ceramic`, `steel`, `slate`, `granite`).*

### HS05a (`slicing_and_shearing_with_blades` | `table_knife_butter_vs_ceramic` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Lina pushes a table knife straight down onto a block of cold butter.
- **C2:** Lina pushes a table knife straight down onto a block of ceramic.
- **T1:** The blade slices deep inside.
- **T2:** The blade stops at the top.
- **Notes:** 13w / 12w; 5w / 6w. Household knife-slicing baseline contrasting cold butter vs ceramic; parent for passive `HS05f`.

### HS05b (`slicing_and_shearing_with_blades` | `utility_knife_cardboard_vs_steel` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Eli pulls a utility knife firmly across a panel of cardboard.
- **C2:** Eli pulls a utility knife firmly across a panel of steel.
- **T1:** The blade parts the panel.
- **T2:** The blade rides over the surface.
- **Notes:** 11w / 11w; 5w / 6w. Workshop utility-knife contrast between cardboard vs steel panel; parent for `HS05g`.

### HS05c (`slicing_and_shearing_with_blades` | `scissors_felt_vs_slate_square` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Hana closes ordinary scissors around a square of felt.
- **C2:** Hana closes ordinary scissors around a square of slate.
- **T1:** The scissors sever the square.
- **T2:** The scissors jam against the edge.
- **Notes:** 9w / 9w; 5w / 6w. Scissors shearing contrast between felt vs slate square with zero metal-foil edge case.

### HS05d (`slicing_and_shearing_with_blades` | `pocketknife_wax_vs_granite_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Beneath a firm pocketknife blade, the left lump is soft wax and the right lump is granite.
- **C2:** Beneath a firm pocketknife blade, the right lump is soft wax and the left lump is granite.
- **T1:** The left lump splits open.
- **T2:** The right lump splits open.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting pocketknife slicing on soft wax vs granite; parent for `HS05e`.

### HS05e (`slicing_and_shearing_with_blades` | `pocketknife_wax_vs_granite_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=HS05d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Beneath a firm pocketknife blade, the right lump is granite and the left lump is soft wax.
- **C2:** Beneath a firm pocketknife blade, the left lump is granite and the right lump is soft wax.
- **T1:** The left lump splits open.
- **T2:** The right lump splits open.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `HS05d`, preserving every word while naming granite first.

### HS05f (`slicing_and_shearing_with_blades` | `table_knife_butter_vs_ceramic` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=HS05a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A table knife is pushed straight down onto a block of cold butter by Lina.
- **C2:** A table knife is pushed straight down onto a block of ceramic by Lina.
- **T1:** The blade slices deep inside.
- **T2:** The blade stops at the top.
- **Notes:** 15w / 14w; 5w / 6w. Matched passive-voice twin of `HS05a` holding targets fixed.

### HS05g (`slicing_and_shearing_with_blades` | `utility_knife_cardboard_vs_steel` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=HS05b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Eli pulls a utility knife firmly across a panel of cardboard.
- **C2:** Eli pulls a utility knife firmly across a panel of steel.
- **T1:** The blade cuts through the panel.
- **T2:** The blade slides over the surface.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym twin of `HS05b` holding contexts fixed.

### HS05h (`slicing_and_shearing_with_blades` | `paring_knife_soap_vs_glass_bar` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Mila draws a paring knife straight down into a soap bar.
- **C2:** Mila draws a paring knife straight down into a glass bar.
- **T1:** The knife shaves off a curl.
- **T2:** The knife halts against the top.
- **Notes:** 11w / 11w; 6w / 6w. Paring-knife slicing contrast between a soap bar vs hard glass bar.

### HS05i (`slicing_and_shearing_with_blades` | `shears_vinyl_tarp_vs_brass_strap` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Ian squeezes kitchen shears across a strap of vinyl tarp.
- **C2:** Ian squeezes kitchen shears across a strap of brass.
- **T1:** The blades clip through the strap.
- **T2:** The blades stall against the strap.
- **Notes:** 10w / 9w; 6w / 6w. Kitchen-shears contrast between cuttable vinyl tarp vs tough brass strap.

---

### Sub-scenario 2.2: `puncturing_and_piercing_with_points` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Sharp points (`thumbtack`, `sewing needle`, `fork tine`, `sharp nail`) pushed by hand enter soft or penetrable materials (`modeling clay`, `foam sponge`, `putty`, `cardboard`) while halting against hard rigid solids (`glass`, `steel`, `slate`, `concrete`).*

### HS06a (`puncturing_and_piercing_with_points` | `thumbtack_clay_vs_glass` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mina sticks a thumbtack point straight into a slab of modeling clay.
- **C2:** Mina sticks a thumbtack point straight into a slab of glass.
- **T1:** The pin sinks into the slab.
- **T2:** The pin halts against the face.
- **Notes:** 12w / 11w; 6w / 6w. Thumbtack puncture baseline contrasting modeling clay vs glass; parent for `HS06e`.

### HS06b (`puncturing_and_piercing_with_points` | `needle_sponge_vs_steel_pad` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sam jabs a sewing needle down against a thick pad of foam sponge.
- **C2:** Sam jabs a sewing needle down against a thick pad of steel.
- **T1:** The needle pokes straight through.
- **T2:** The needle stalls on the surface.
- **Notes:** 13w / 12w; 5w / 6w. Matched-thickness needle puncture contrast between foam sponge vs steel; zero context negation, parent for `HS06f`.

### HS06c (`puncturing_and_piercing_with_points` | `fork_tine_putty_vs_slate` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen stabs a fork tine firmly onto a block of putty.
- **C2:** Owen stabs a fork tine firmly onto a block of slate.
- **T1:** The tine buries into the block.
- **T2:** The tine stops at the face.
- **Notes:** 11w / 11w; 6w / 6w. Point-penetration contrast using a fork tine against putty vs slate.

### HS06d (`puncturing_and_piercing_with_points` | `nail_cardboard_vs_concrete_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Pushed by a sharp nail, the left board is cardboard and the right board is concrete.
- **C2:** Pushed by a sharp nail, the right board is cardboard and the left board is concrete.
- **T1:** The left board lets the nail enter.
- **T2:** The right board lets the nail enter.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting puncture resistance of cardboard vs concrete; parent for converse `HS06g`.

### HS06e (`puncturing_and_piercing_with_points` | `thumbtack_clay_vs_glass` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=HS06a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mina drives a thumbtack point straight into a slab of modeling clay.
- **C2:** Mina drives a thumbtack point straight into a slab of glass.
- **T1:** The pin sinks into the slab.
- **T2:** The pin halts against the face.
- **Notes:** 12w / 11w; 6w / 6w. Matched synonym-predicate twin of `HS06a` replacing `sticks` with `drives`.

### HS06f (`puncturing_and_piercing_with_points` | `needle_sponge_vs_steel_pad` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=HS06b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sam jabs a sewing needle down against a thick pad of foam sponge.
- **C2:** Sam jabs a sewing needle down against a thick pad of steel.
- **T1:** The needle does not stall outside.
- **T2:** The needle does not poke through.
- **Notes:** 13w / 12w; 6w / 6w. Matched negated-target twin of `HS06b` with zero negation words in either context.

### HS06g (`puncturing_and_piercing_with_points` | `nail_cardboard_vs_concrete_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=HS06d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Pushed by a sharp nail, the left board is cardboard and the right board is concrete.
- **C2:** Pushed by a sharp nail, the right board is cardboard and the left board is concrete.
- **T1:** The right board blocks the nail.
- **T2:** The left board blocks the nail.
- **Notes:** 16w / 16w; 6w / 6w. Matched converse-polarity twin of `HS06d` querying which board blocks the nail.

### HS06h (`puncturing_and_piercing_with_points` | `skewer_cold_butter_vs_ceramic_block` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Rosa drives a wooden skewer straight down onto a block of cold butter.
- **C2:** Rosa drives a wooden skewer straight down onto a block of ceramic.
- **T1:** The skewer slides deep inside.
- **T2:** The skewer stays outside the block.
- **Notes:** 13w / 12w; 5w / 6w. Household skewer puncture contrast between cold butter vs hard ceramic.

### HS06i (`puncturing_and_piercing_with_points` | `steel_awl_burlap_vs_granite_square` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Evan sticks a steel awl straight down onto a square of burlap.
- **C2:** Evan sticks a steel awl straight down onto a square of granite.
- **T1:** The point pierces the square.
- **T2:** The point rests against the top.
- **Notes:** 12w / 12w; 5w / 6w. Steel-awl puncture contrast between penetrable burlap vs hard granite.

---

### Sub-scenario 2.3: `surface_indentation_and_imprinting` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Firm blunt pressure (`brass` stamp, thumb, `steel` bolt head, heavy coin) leaves a clear localized dent or sunken imprint on soft yielding solids (`putty`, `modeling clay`, `soap bar`, `soft wax`), whereas hard solids (`granite`, `glass`, `iron`) stay smooth and undented.*

### HS07a (`surface_indentation_and_imprinting` | `brass_stamp_putty_vs_granite` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Kira presses a brass stamp hard onto a smooth slab of putty.
- **C2:** Kira presses a brass stamp hard onto a smooth slab of granite.
- **T1:** The slab dents under the stamp.
- **T2:** The slab stays smooth and undented.
- **Notes:** 12w / 12w; 6w / 6w. Workshop indentation baseline contrasting brass stamp on putty vs granite; parent for `HS07e`.

### HS07b (`surface_indentation_and_imprinting` | `thumb_clay_vs_glass_disc` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo leans his thumb hard against a smooth disc of modeling clay.
- **C2:** Leo leans his thumb hard against a smooth disc of glass.
- **T1:** The disc holds a deep hollow.
- **T2:** The disc resists the thumb completely.
- **Notes:** 12w / 11w; 6w / 6w. Thumb-imprint contrast between modeling clay vs glass; zero context negation, parent for `HS07f`.

### HS07c (`surface_indentation_and_imprinting` | `bolt_head_soap_vs_granite_bar` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Vera forces a steel bolt head hard onto a soap bar.
- **C2:** Vera forces a steel bolt head hard onto a granite bar.
- **T1:** The bar gains a sunken print.
- **T2:** The bar keeps a smooth face.
- **Notes:** 11w / 11w; 6w / 6w. Indentation contrast using a steel bolt head on a soap bar vs granite bar; parent for past-tense `HS07g`.

### HS07d (`surface_indentation_and_imprinting` | `heavy_coin_wax_vs_iron_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stamped by a heavy coin, the left cube is soft wax and the right cube is iron.
- **C2:** Stamped by a heavy coin, the right cube is soft wax and the left cube is iron.
- **T1:** The left cube shows a rim pit.
- **T2:** The right cube shows a rim pit.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting coin indentation on soft wax vs iron; parent for converse `HS07h`.

### HS07e (`surface_indentation_and_imprinting` | `brass_stamp_putty_vs_granite` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=HS07a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Kira pushes a brass stamp hard onto a smooth slab of putty.
- **C2:** Kira pushes a brass stamp hard onto a smooth slab of granite.
- **T1:** The slab dents under the stamp.
- **T2:** The slab stays smooth and undented.
- **Notes:** 12w / 12w; 6w / 6w. Matched synonym-predicate twin of `HS07a` replacing `presses` with `pushes`.

### HS07f (`surface_indentation_and_imprinting` | `thumb_clay_vs_glass_disc` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=HS07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo leans his thumb hard against a smooth disc of modeling clay.
- **C2:** Leo leans his thumb hard against a smooth disc of glass.
- **T1:** The disc does not stay level.
- **T2:** The disc does not take a hollow.
- **Notes:** 12w / 11w; 6w / 7w. Matched negated-target twin of `HS07b` with zero negation words in either context.

### HS07g (`surface_indentation_and_imprinting` | `bolt_head_soap_vs_granite_bar` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=HS07c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Vera forced a steel bolt head hard onto a soap bar.
- **C2:** Vera forced a steel bolt head hard onto a granite bar.
- **T1:** The bar gained a sunken print.
- **T2:** The bar kept a smooth face.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense twin of `HS07c`.

### HS07h (`surface_indentation_and_imprinting` | `heavy_coin_wax_vs_iron_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=HS07d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stamped by a heavy coin, the left cube is soft wax and the right cube is iron.
- **C2:** Stamped by a heavy coin, the right cube is soft wax and the left cube is iron.
- **T1:** The right cube remains unblemished.
- **T2:** The left cube remains unblemished.
- **Notes:** 17w / 17w; 5w / 5w. Matched converse-polarity twin of `HS07d` querying which cube remains unblemished.

### HS07i (`surface_indentation_and_imprinting` | `wood_peg_butter_vs_slate_slab` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ava leans a wooden peg hard onto a slab of cold butter.
- **C2:** Ava leans a wooden peg hard onto a slab of slate.
- **T1:** The peg sinks a round pit.
- **T2:** The peg leaves the face unmarred.
- **Notes:** 12w / 11w; 6w / 6w. Blunt-peg indentation contrast between cold butter vs rigid slate.

### HS07j (`surface_indentation_and_imprinting` | `iron_nut_putty_vs_brick_block` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Noah clamps an iron nut hard onto a smooth block of putty.
- **C2:** Noah clamps an iron nut hard onto a smooth block of brick.
- **T1:** The nut stamps a sharp ring.
- **T2:** The block preserves a smooth top.
- **Notes:** 12w / 12w; 6w / 6w. Workshop clamp-indentation contrast between yielding putty vs hard brick.

---

### Sub-scenario 2.4: `reverse_cutting_and_indentation_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a blade cuts through a panel or block, whether a boot heel leaves a pit, or which of two pads takes a thumbtack hole diagnoses either the hidden substance (`cardboard` vs `steel`, `cold butter` vs `ceramic`) or relative softness.*

### HS08a (`reverse_cutting_and_indentation_diagnosis` | `utility_knife_cardboard_vs_steel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Pulled firmly across a panel, a utility knife cuts right through on one pass.
- **C2:** Pulled firmly across a panel, a utility knife stops short along the hard face.
- **T1:** The panel consists of cardboard.
- **T2:** The panel consists of steel.
- **Notes:** 14w / 14w; 5w / 5w. Reverse material diagnosis from utility-knife cutting vs halting; parent for `HS08f`.

### HS08b (`reverse_cutting_and_indentation_diagnosis` | `table_knife_butter_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** When a table knife pushes down onto a block, the edge sinks deep inside.
- **C2:** When a table knife pushes down onto a block, the edge halts on top.
- **T1:** The block is cold butter.
- **T2:** The block is ceramic.
- **Notes:** 14w / 14w; 5w / 4w. Reverse household diagnosis from table-knife penetration vs stopping; parent for past-tense `HS08g`.

### HS08c (`reverse_cutting_and_indentation_diagnosis` | `boot_heel_indentation_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Stepped on hard by a boot heel, a slab keeps a sunken pit on its face.
- **C2:** Stepped on hard by a boot heel, a slab stays completely level and unmarked.
- **T1:** The slab yields to pressure.
- **T2:** The slab resists indentation.
- **Notes:** 16w / 14w; 5w / 4w. Anonymous-substance reverse diagnosis inferring indentation resistance from boot-heel imprint vs unmarked face.

### HS08d (`reverse_cutting_and_indentation_diagnosis` | `thumbtack_pads_softness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Poked by a thumbtack, the front pad takes a hole while the back pad stays intact.
- **C2:** Poked by a thumbtack, the back pad takes a hole while the front pad stays intact.
- **T1:** The front pad is softer.
- **T2:** The back pad is softer.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse puncture diagnosis; parent for `HS08e`.

### HS08e (`reverse_cutting_and_indentation_diagnosis` | `thumbtack_pads_softness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=HS08d` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Poked by a thumbtack, the back pad stays intact while the front pad takes a hole.
- **C2:** Poked by a thumbtack, the front pad stays intact while the back pad takes a hole.
- **T1:** The front pad is softer.
- **T2:** The back pad is softer.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `HS08d`, preserving every word while naming the intact pad first.

### HS08f (`reverse_cutting_and_indentation_diagnosis` | `utility_knife_cardboard_vs_steel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=HS08a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Pulled firmly across a panel, a utility knife cuts right through on one pass.
- **C2:** Pulled firmly across a panel, a utility knife stops short along the hard face.
- **T1:** Cardboard forms the panel.
- **T2:** Steel forms the panel.
- **Notes:** 14w / 14w; 4w / 4w. Matched target-synonym twin of `HS08a` holding contexts fixed.

### HS08g (`reverse_cutting_and_indentation_diagnosis` | `table_knife_butter_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=HS08b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** When a table knife pushed down onto a block, the edge sank deep inside.
- **C2:** When a table knife pushed down onto a block, the edge halted on top.
- **T1:** The block was cold butter.
- **T2:** The block was ceramic.
- **Notes:** 14w / 14w; 5w / 4w. Matched past-tense twin of `HS08b`.

### HS08h (`reverse_cutting_and_indentation_diagnosis` | `paring_knife_wax_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Drawn straight across a lump, a paring knife carves a thick ribbon off.
- **C2:** Drawn straight across a lump, a paring knife stops dead on the edge.
- **T1:** Soft wax forms the lump.
- **T2:** Granite forms the lump.
- **Notes:** 13w / 13w; 5w / 4w. Reverse carving diagnosis contrasting soft wax vs hard granite.

### HS08i (`reverse_cutting_and_indentation_diagnosis` | `needle_sponge_vs_steel_pad_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Jabbed by a sewing needle, a thick pad lets the point pass straight through.
- **C2:** Jabbed by a sewing needle, a thick pad stops the point right outside.
- **T1:** The pad uses foam sponge.
- **T2:** The pad uses steel.
- **Notes:** 14w / 13w; 5w / 4w. Reverse puncture diagnosis contrasting penetrable foam sponge vs solid steel.

---

## Skill 3: `hardness_and_surface_dissociation` (`HS09a–HS12j`, 4 sub-scenarios, 39 pairs, 2 grids)

*Plain definition: Decouples scratch, cutting, puncture, and indentation resistance from misleading surface cues—metal vs. hard nonmetal, brittle impact fragility vs. surface scratch hardness, heavy weight or bulk rigidity vs. surface softness, and slab thickness vs. penetration resistance—with two strict 2×2 `cue_alignment × mention_order` grids (`HS09`, `HS12`).*

### Sub-scenario 3.1: `metal_cue_vs_hard_nonmetal` (10 pairs: 6 core + 4 ctrl; Grid `HS09`)
*Plain goal: Breaks the metal-is-always-harder heuristic—contrasting hard `steel` scratching `oak wood` against hard nonmetals (`ceramic`, `glass`, `granite`) scratching softer metals (`aluminum`, `copper`, `brass`).*

### HS09a (`metal_cue_vs_hard_nonmetal` | `scratch_metal_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=HS09b` | `grid=HS09` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Worked edge to edge, the left tile is oak wood and the right tile is steel.
- **C2:** Worked edge to edge, the right tile is oak wood and the left tile is steel.
- **T1:** The left tile gets scratched.
- **T2:** The right tile gets scratched.
- **Notes:** 16w / 16w; 5w / 5w. Grid `HS09` aligned cell (metal steel beats nonmetal oak wood), correct entity first; parent for `HS09e`.

### HS09b (`metal_cue_vs_hard_nonmetal` | `scratch_metal_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=HS09a` | `grid=HS09` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Worked edge to edge, the left tile is aluminum and the right tile is ceramic.
- **C2:** Worked edge to edge, the right tile is aluminum and the left tile is ceramic.
- **T1:** The left tile gets scratched.
- **T2:** The right tile gets scratched.
- **Notes:** 15w / 15w; 5w / 5w. Grid `HS09` conflicting cell (nonmetal ceramic beats metal aluminum), correct entity first; parent for `HS09f`.

### HS09c (`metal_cue_vs_hard_nonmetal` | `glass_rim_copper_vs_granite_coaster` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ada slides a glass mug rim firmly across a copper coaster.
- **C2:** Ada slides a glass mug rim firmly across a granite coaster.
- **T1:** The coaster acquires deep grooves.
- **T2:** The coaster stays completely smooth.
- **Notes:** 11w / 11w; 5w / 5w. Household conflicting dissociation where nonmetal glass scratches metal copper while granite resists; parent for passive `HS09g`.

### HS09d (`metal_cue_vs_hard_nonmetal` | `granite_pebble_brass_vs_ceramic_mug` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Ben scrapes a granite pebble firmly along a brass camp mug.
- **C2:** Ben scrapes a granite pebble firmly along a ceramic camp mug.
- **T1:** The mug suffers a clear score.
- **T2:** The mug holds a smooth finish.
- **Notes:** 11w / 11w; 6w / 6w. Camp-mug conflicting dissociation where granite scratches brass while ceramic resists; parent for `HS09h`.

### HS09e (`metal_cue_vs_hard_nonmetal` | `scratch_metal_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=HS09a` | `grid=HS09` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Worked edge to edge, the right tile is steel and the left tile is oak wood.
- **C2:** Worked edge to edge, the left tile is steel and the right tile is oak wood.
- **T1:** The left tile gets scratched.
- **T2:** The right tile gets scratched.
- **Notes:** 16w / 16w; 5w / 5w. Grid `HS09` aligned mention-order twin of `HS09a`, preserving every word while naming oak wood second.

### HS09f (`metal_cue_vs_hard_nonmetal` | `scratch_metal_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=HS09b` | `grid=HS09` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Worked edge to edge, the right tile is ceramic and the left tile is aluminum.
- **C2:** Worked edge to edge, the left tile is ceramic and the right tile is aluminum.
- **T1:** The left tile gets scratched.
- **T2:** The right tile gets scratched.
- **Notes:** 15w / 15w; 5w / 5w. Grid `HS09` conflicting mention-order twin of `HS09b`, preserving every word while naming aluminum second.

### HS09g (`metal_cue_vs_hard_nonmetal` | `glass_rim_copper_vs_granite_coaster` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=HS09c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A glass mug rim is slid firmly across a copper coaster by Ada.
- **C2:** A glass mug rim is slid firmly across a granite coaster by Ada.
- **T1:** The coaster acquires deep grooves.
- **T2:** The coaster stays completely smooth.
- **Notes:** 13w / 13w; 5w / 5w. Matched passive-voice twin of `HS09c` holding targets fixed.

### HS09h (`metal_cue_vs_hard_nonmetal` | `granite_pebble_brass_vs_ceramic_mug` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=HS09d` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Ben drags a granite pebble firmly along a brass camp mug.
- **C2:** Ben drags a granite pebble firmly along a ceramic camp mug.
- **T1:** The mug suffers a clear score.
- **T2:** The mug holds a smooth finish.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `HS09d` replacing `scrapes` with `drags`.

### HS09i (`metal_cue_vs_hard_nonmetal` | `glass_corner_aluminum_vs_granite_rail` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Clara slides a glass corner firmly along an aluminum rail.
- **C2:** Clara slides a glass corner firmly along a granite rail.
- **T1:** The rail picks up a score.
- **T2:** The rail resists the glass edge.
- **Notes:** 10w / 10w; 6w / 6w. Conflicting dissociation where nonmetal glass scratches metal aluminum while granite resists.

### HS09j (`metal_cue_vs_hard_nonmetal` | `sandstone_corner_iron_vs_granite_sign` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A sandstone corner grinds firmly across an iron trail sign.
- **C2:** A sandstone corner grinds firmly across a granite trail sign.
- **T1:** The sign gains a bright furrow.
- **T2:** The sign keeps a smooth face.
- **Notes:** 10w / 10w; 6w / 6w. Trail-sign dissociation where hard sandstone scratches iron while granite stays smooth.

---

### Sub-scenario 3.2: `hard_to_scratch_vs_brittle_to_impact` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Decouples surface scratch and cut resistance from impact toughness—fragile solids (`glass`, `ceramic`) still resist scratching and slicing, whereas tough unbreakable solids (`hard plastic`, `leather`, `rubber`, `aluminum`) still take scratches or cuts.*

### HS10a (`hard_to_scratch_vs_brittle_to_impact` | `brass_fork_breakable_glass_vs_plastic_dish` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Zoe rakes a brass fork tine firmly across a breakable glass dish.
- **C2:** Zoe rakes a brass fork tine firmly across an unbreakable hard plastic dish.
- **T1:** The dish resists the metal tine.
- **T2:** The dish takes a clear scratch.
- **Notes:** 12w / 13w; 6w / 6w. Kitchen dish dissociation contrasting scratch-resistant breakable glass vs soft unbreakable hard plastic; parent for `HS10e`.

### HS10b (`hard_to_scratch_vs_brittle_to_impact` | `utility_knife_brittle_ceramic_vs_leather_coaster` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Caleb works a utility knife firmly across a brittle ceramic coaster.
- **C2:** Caleb works a utility knife firmly across a tough leather coaster.
- **T1:** The blade stalls along the top.
- **T2:** The blade cuts into the coaster.
- **Notes:** 11w / 11w; 6w / 6w. Coaster dissociation contrasting cut-resistant brittle ceramic vs cuttable tough leather; zero context negation, parent for `HS10f`.

### HS10c (`hard_to_scratch_vs_brittle_to_impact` | `brass_key_fragile_glass_vs_rubber_lid` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A brass key grinds firmly against a fragile glass lid.
- **C2:** A brass key grinds firmly against a tough rubber lid.
- **T1:** The lid keeps a smooth face.
- **T2:** The lid bears a scuff mark.
- **Notes:** 10w / 10w; 6w / 6w. Lid dissociation contrasting fragile glass resisting a brass key vs tough rubber scuffing; parent for past-tense `HS10h`.

### HS10d (`hard_to_scratch_vs_brittle_to_impact` | `iron_nail_brittle_ceramic_vs_aluminum_tag_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Under a dragging iron nail, the left tag is brittle ceramic and the right tag is tough aluminum.
- **C2:** Under a dragging iron nail, the right tag is brittle ceramic and the left tag is tough aluminum.
- **T1:** The right tag gains a furrow.
- **T2:** The left tag gains a furrow.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting brittle ceramic vs tough aluminum tags; parent for converse `HS10g`.

### HS10e (`hard_to_scratch_vs_brittle_to_impact` | `brass_fork_breakable_glass_vs_plastic_dish` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=HS10a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Zoe rakes a brass fork tine firmly across a breakable glass dish.
- **C2:** Zoe rakes a brass fork tine firmly across an unbreakable hard plastic dish.
- **T1:** The dish stays smooth and unmarked.
- **T2:** The dish picks up a groove.
- **Notes:** 12w / 13w; 6w / 6w. Matched target-synonym twin of `HS10a` holding contexts fixed.

### HS10f (`hard_to_scratch_vs_brittle_to_impact` | `utility_knife_brittle_ceramic_vs_leather_coaster` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=HS10b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Caleb works a utility knife firmly across a brittle ceramic coaster.
- **C2:** Caleb works a utility knife firmly across a tough leather coaster.
- **T1:** The blade does not cut inside.
- **T2:** The blade does not stall outside.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `HS10b` with zero negation words in either context.

### HS10g (`hard_to_scratch_vs_brittle_to_impact` | `iron_nail_brittle_ceramic_vs_aluminum_tag_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=HS10d` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Under a dragging iron nail, the left tag is brittle ceramic and the right tag is tough aluminum.
- **C2:** Under a dragging iron nail, the right tag is brittle ceramic and the left tag is tough aluminum.
- **T1:** The left tag escapes any scratch.
- **T2:** The right tag escapes any scratch.
- **Notes:** 18w / 18w; 6w / 6w. Matched converse-polarity twin of `HS10d` querying which tag escapes scratching.

### HS10h (`hard_to_scratch_vs_brittle_to_impact` | `brass_key_fragile_glass_vs_rubber_lid` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=HS10c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A brass key ground firmly against a fragile glass lid.
- **C2:** A brass key ground firmly against a tough rubber lid.
- **T1:** The lid kept a smooth face.
- **T2:** The lid bore a scuff mark.
- **Notes:** 10w / 10w; 6w / 6w. Matched past-tense twin of `HS10c`.

### HS10i (`hard_to_scratch_vs_brittle_to_impact` | `pocketknife_brittle_glass_vs_tough_rubber` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Felix draws a pocketknife firmly across a brittle glass block.
- **C2:** Felix draws a pocketknife firmly across a tough rubber block.
- **T1:** The blade glides off the face.
- **T2:** The blade slices into the block.
- **Notes:** 10w / 10w; 6w / 6w. Dissociation contrasting cut-resistant brittle glass vs cuttable tough rubber.

### HS10j (`hard_to_scratch_vs_brittle_to_impact` | `iron_bolt_fragile_ceramic_vs_tough_oak` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** An iron bolt rakes hard along a fragile ceramic post.
- **C2:** An iron bolt rakes hard along a tough oak wood post.
- **T1:** The post stays clean and smooth.
- **T2:** The post picks up deep grooves.
- **Notes:** 10w / 11w; 6w / 6w. Dissociation contrasting scratch-resistant fragile ceramic vs scratchable tough oak wood.

---

### Sub-scenario 3.3: `heavy_or_rigid_vs_surface_softness` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Decouples bulk weight and stiffness from surface scratch resistance—heavy `copper` and stiff rigid solids (`dry plaster`, `oak wood`, `chalk`) still take grooves or chisel cuts while lighter hard solids (`ceramic`, `granite`) stay unmarked.*

### HS11a (`heavy_or_rigid_vs_surface_softness` | `iron_file_heavy_copper_vs_ceramic_weight` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Maya files an iron edge firmly across a heavy copper weight.
- **C2:** Maya files an iron edge firmly across a lighter ceramic weight.
- **T1:** The weight takes bright grooves.
- **T2:** The weight stays smooth and unmarred.
- **Notes:** 11w / 11w; 5w / 6w. Workshop weight dissociation contrasting heavy soft copper vs lighter hard ceramic; parent for `HS11e`.

### HS11b (`heavy_or_rigid_vs_surface_softness` | `brass_buckle_rigid_plaster_vs_granite_wall` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tariq rakes a brass buckle firmly along a rigid dry plaster wall.
- **C2:** Tariq rakes a brass buckle firmly along a rigid granite wall.
- **T1:** The buckle carves a dusty line.
- **T2:** The buckle glides off unmarked.
- **Notes:** 12w / 11w; 6w / 5w. Wall dissociation contrasting rigid soft dry plaster vs rigid granite; zero context negation, parent for `HS11f`.

### HS11c (`heavy_or_rigid_vs_surface_softness` | `steel_cleat_stiff_oak_vs_granite_bench` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A steel cleat grinds across a stiff oak wood bench.
- **C2:** A steel cleat grinds across a stiff granite bench.
- **T1:** The bench picks up a gouge.
- **T2:** The bench holds a clean face.
- **Notes:** 10w / 9w; 6w / 6w. Park bench dissociation contrasting stiff scratchable oak wood vs stiff granite; parent for past-tense `HS11g`.

### HS11d (`heavy_or_rigid_vs_surface_softness` | `iron_chisel_stiff_chalk_vs_granite_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Met by an iron chisel, the front chunk is stiff chalk and the back chunk is granite.
- **C2:** Met by an iron chisel, the back chunk is stiff chalk and the front chunk is granite.
- **T1:** The front chunk yields under the blade.
- **T2:** The back chunk yields under the blade.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`front` ↔ `back`) contrasting stiff soft chalk vs granite under a chisel.

### HS11e (`heavy_or_rigid_vs_surface_softness` | `iron_file_heavy_copper_vs_ceramic_weight` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=HS11a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Maya draws an iron edge firmly across a heavy copper weight.
- **C2:** Maya draws an iron edge firmly across a lighter ceramic weight.
- **T1:** The weight takes bright grooves.
- **T2:** The weight stays smooth and unmarred.
- **Notes:** 11w / 11w; 5w / 6w. Matched synonym-predicate twin of `HS11a` replacing `files` with `draws`.

### HS11f (`heavy_or_rigid_vs_surface_softness` | `brass_buckle_rigid_plaster_vs_granite_wall` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=HS11b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tariq rakes a brass buckle firmly along a rigid dry plaster wall.
- **C2:** Tariq rakes a brass buckle firmly along a rigid granite wall.
- **T1:** The buckle does not glide off unmarked.
- **T2:** The buckle does not carve a line.
- **Notes:** 12w / 11w; 7w / 7w. Matched negated-target twin of `HS11b` with zero negation words in either context.

### HS11g (`heavy_or_rigid_vs_surface_softness` | `steel_cleat_stiff_oak_vs_granite_bench` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=HS11c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A steel cleat ground across a stiff oak wood bench.
- **C2:** A steel cleat ground across a stiff granite bench.
- **T1:** The bench picked up a gouge.
- **T2:** The bench held a clean face.
- **Notes:** 10w / 9w; 6w / 6w. Matched past-tense twin of `HS11c`.

### HS11h (`heavy_or_rigid_vs_surface_softness` | `iron_nail_heavy_brass_vs_light_glass_tray` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ivy pulls an iron nail firmly across a heavy brass tray.
- **C2:** Ivy pulls an iron nail firmly across a lighter glass tray.
- **T1:** The tray suffers a bright score.
- **T2:** The tray resists the sharp point.
- **Notes:** 11w / 11w; 6w / 6w. Weight-vs-hardness dissociation contrasting heavy soft brass vs lighter hard glass.

### HS11i (`heavy_or_rigid_vs_surface_softness` | `copper_coin_stiff_charcoal_vs_glass_slab` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A copper coin slides firmly across a stiff slab of charcoal.
- **C2:** A copper coin slides firmly across a stiff slab of glass.
- **T1:** The slab gains a pale furrow.
- **T2:** The slab keeps a clean face.
- **Notes:** 11w / 11w; 6w / 6w. Rigidity-vs-hardness dissociation contrasting stiff soft charcoal vs stiff hard glass.

---

### Sub-scenario 3.4: `thickness_cue_vs_surface_penetration` (10 pairs: 6 core + 4 ctrl; Grid `HS12`)
*Plain goal: Breaks the thicker-slab-is-harder-to-penetrate heuristic—thick soft solids (`modeling clay`, `cold butter`, `putty`) still admit thumbtacks, kitchen knives, and skewers, while thin hard solids (`glass`, `ceramic`, `slate`) still block them.*

### HS12a (`thickness_cue_vs_surface_penetration` | `puncture_thickness_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=HS12b` | `grid=HS12` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Jabbed with a thumbtack, the left slab is thin modeling clay and the right slab is thick glass.
- **C2:** Jabbed with a thumbtack, the right slab is thin modeling clay and the left slab is thick glass.
- **T1:** The left slab admits the pin.
- **T2:** The right slab admits the pin.
- **Notes:** 18w / 18w; 6w / 6w. Grid `HS12` aligned cell (`thin` aligns with puncturing, `thick` with blocking), correct entity first; parent for `HS12e`.

### HS12b (`thickness_cue_vs_surface_penetration` | `puncture_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=HS12a` | `grid=HS12` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Jabbed with a thumbtack, the left slab is thick modeling clay and the right slab is thin glass.
- **C2:** Jabbed with a thumbtack, the right slab is thick modeling clay and the left slab is thin glass.
- **T1:** The left slab admits the pin.
- **T2:** The right slab admits the pin.
- **Notes:** 18w / 18w; 6w / 6w. Grid `HS12` conflicting cell (`thick` conflicts with puncturing, `thin` with blocking), correct entity first; parent for `HS12f`.

### HS12c (`thickness_cue_vs_surface_penetration` | `knife_chop_thick_butter_vs_thin_ceramic` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Jonah chops a kitchen knife down onto a thick layer of cold butter.
- **C2:** Jonah chops a kitchen knife down onto a thin layer of ceramic.
- **T1:** The knife slices straight down.
- **T2:** The knife stops at the face.
- **Notes:** 13w / 12w; 5w / 6w. Kitchen chopping dissociation contrasting thick cold butter vs thin ceramic; parent for `HS12g`.

### HS12d (`thickness_cue_vs_surface_penetration` | `skewer_thick_putty_vs_thin_slate_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Stabbed with a wooden skewer, the front pad is thick putty and the back pad is thin slate.
- **C2:** Stabbed with a wooden skewer, the back pad is thick putty and the front pad is thin slate.
- **T1:** The front pad takes the skewer.
- **T2:** The back pad takes the skewer.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting thick putty vs thin slate; parent for converse `HS12h`.

### HS12e (`thickness_cue_vs_surface_penetration` | `puncture_thickness_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=HS12a` | `grid=HS12` | `row_factor=aligned` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Jabbed with a thumbtack, the right slab is thick glass and the left slab is thin modeling clay.
- **C2:** Jabbed with a thumbtack, the left slab is thick glass and the right slab is thin modeling clay.
- **T1:** The left slab admits the pin.
- **T2:** The right slab admits the pin.
- **Notes:** 18w / 18w; 6w / 6w. Grid `HS12` aligned mention-order twin of `HS12a`, preserving every word while naming thin modeling clay second.

### HS12f (`thickness_cue_vs_surface_penetration` | `puncture_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=HS12b` | `grid=HS12` | `row_factor=conflicting` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Jabbed with a thumbtack, the right slab is thin glass and the left slab is thick modeling clay.
- **C2:** Jabbed with a thumbtack, the left slab is thin glass and the right slab is thick modeling clay.
- **T1:** The left slab admits the pin.
- **T2:** The right slab admits the pin.
- **Notes:** 18w / 18w; 6w / 6w. Grid `HS12` conflicting mention-order twin of `HS12b`, preserving every word while naming thick modeling clay second.

### HS12g (`thickness_cue_vs_surface_penetration` | `knife_chop_thick_butter_vs_thin_ceramic` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=HS12c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Jonah chops a kitchen knife down onto a thick layer of cold butter.
- **C2:** Jonah chops a kitchen knife down onto a thin layer of ceramic.
- **T1:** The knife cuts deep inside.
- **T2:** The knife halts on top.
- **Notes:** 13w / 12w; 5w / 5w. Matched target-synonym twin of `HS12c` holding contexts fixed.

### HS12h (`thickness_cue_vs_surface_penetration` | `skewer_thick_putty_vs_thin_slate_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=HS12d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Stabbed with a wooden skewer, the front pad is thick putty and the back pad is thin slate.
- **C2:** Stabbed with a wooden skewer, the back pad is thick putty and the front pad is thin slate.
- **T1:** The back pad blocks the skewer.
- **T2:** The front pad blocks the skewer.
- **Notes:** 18w / 18w; 6w / 6w. Matched converse-polarity twin of `HS12d` querying which pad blocks the skewer.

### HS12i (`thickness_cue_vs_surface_penetration` | `paring_knife_thick_soap_vs_thin_ceramic` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A paring knife pushes down onto a thick soap bar.
- **C2:** A paring knife pushes down onto a thin ceramic bar.
- **T1:** The blade cuts into the bar.
- **T2:** The blade halts on the top.
- **Notes:** 10w / 10w; 6w / 6w. Thickness-vs-cutting dissociation contrasting thick cuttable soap bar vs thin hard ceramic bar.

### HS12j (`thickness_cue_vs_surface_penetration` | `brass_stamp_thick_wax_vs_thin_granite` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A brass stamp bears down onto a thick slab of soft wax.
- **C2:** A brass stamp bears down onto a thin slab of granite.
- **T1:** The slab holds a sunken print.
- **T2:** The slab keeps a level face.
- **Notes:** 12w / 11w; 6w / 6w. Thickness-vs-indentation dissociation contrasting thick soft wax vs thin hard granite.
