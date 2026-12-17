# Permeability, filtration, and containment family draft — v0.1 (118 pairs: 64 core + 54 matched controls; 2 grids)

Unscored design draft for `permeability_filtration_and_containment`, Family 2 of 5 planned families in the `material_properties_pilot` domain (`states_of_matter_and_compressibility`, `permeability_filtration_and_containment`, `deformability_and_fracture`, `hardness_and_surface_resistance`, `optical_properties`).

- **Weighting:** `domain (material_properties) -> family (permeability_filtration_and_containment) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **waterproof vs. porous/absorbent materials, mesh/sieve size-selective filtration across mixtures, airtight vs. breathable barriers for gases and odors, and permeability cue dissociations** across everyday materials from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No bulk state-of-matter shape retention, gas compressibility, or granular piling contrasts** → covered in Family 1 (`states_of_matter_and_compressibility`).
  - **No single-object rigid geometric fit/clearance** → covered in `physical_relations_pilot` (`fit`).
  - **No wet mechanical tearing/weakening or dry fracture** → deferred to Family 3 (`deformability_and_fracture`).
  - **No buoyancy, floating/sinking, or flooded hull contrasts** → covered in `physical_dynamics_pilot` (`buoyancy_and_density`).
  - **No thermal insulation or condensation contrasts** → covered in `physical_interactions_pilot` (`thermal_interactions`).
- **Scene minimalism & length caps:** Default to **1 material/object + 1 test substance/environment** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"` or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `waterproof_vs_porous_and_absorbent` | `shedding_rain_and_spills`, `soaking_up_vs_beading_on_top`, `liquid_containment_and_linings`, `reverse_waterproof_or_absorbent` | Drafted | `PF01a–PF04g` | 29 (16 core + 13 ctrl) |
| `mesh_sieve_and_filtration` | `separating_liquids_from_solids`, `sifting_fine_from_coarse_dry_solids`, `matching_filter_fineness_to_particles`, `reverse_sieve_or_filter_diagnosis` | Drafted | `PF05a–PF08g` | 29 (16 core + 13 ctrl) |
| `airtight_vs_breathable_barriers` | `holding_inflated_air_and_gas`, `blocking_airflow_and_smoke`, `trapping_odors_and_vapors`, `reverse_airtight_or_breathable` | Drafted | `PF09a–PF12g` | 29 (16 core + 13 ctrl) |
| `permeability_and_containment_dissociation` | `rigid_and_heavy_vs_waterproof`, `thick_soft_layers_vs_thin_film`, `holding_fine_solids_vs_blocking_fluids`, `opacity_cue_vs_permeability` | Drafted | `PF13a–PF16h` | 31 (16 core + 15 ctrl; 2 grids) |
| **Total** | **16 sub-scenarios drafted** | **Drafted** | **`PF01a–PF16h`** | **118 (64 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (52 base + 2 grid-supplement = 54 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (8 base + 2 grid supplement):** `PF01d↔PF01e`, `PF04d↔PF04e`, `PF05d↔PF05e`, `PF08d↔PF08e`, `PF09d↔PF09e`, `PF12d↔PF12e`, `PF13a↔PF13e`, `PF13b↔PF13f`, `PF16a↔PF16e` *(supplement)*, `PF16b↔PF16f` *(supplement)*
- **`context_voice=passive` (4):** `PF01a↔PF01f`, `PF05a↔PF05f`, `PF09a↔PF09f`, `PF13c↔PF13g`
- **`synonym_predicate` (8):** `PF02a↔PF02e`, `PF03a↔PF03e`, `PF06a↔PF06e`, `PF07a↔PF07e`, `PF10a↔PF10e`, `PF11a↔PF11e`, `PF13d↔PF13h`, `PF15a↔PF15e`
- **`target_synonym` (8):** `PF01b↔PF01g`, `PF04a↔PF04f`, `PF05b↔PF05g`, `PF08a↔PF08f`, `PF09b↔PF09g`, `PF12a↔PF12f`, `PF14a↔PF14e`, `PF16c↔PF16g`
- **`target_form=negated` (8, zero context negation):** `PF02b↔PF02f`, `PF03b↔PF03f`, `PF06b↔PF06f`, `PF07b↔PF07f`, `PF10b↔PF10f`, `PF11b↔PF11f`, `PF14b↔PF14f`, `PF15b↔PF15f`
- **`target_polarity=converse` (8):** `PF02d↔PF02g`, `PF03d↔PF03h`, `PF06d↔PF06g`, `PF07d↔PF07h`, `PF10d↔PF10g`, `PF11d↔PF11h`, `PF14d↔PF14g`, `PF16d↔PF16h`
- **`tense=past` (8):** `PF03c↔PF03g`, `PF04b↔PF04g`, `PF07c↔PF07g`, `PF08b↔PF08g`, `PF11c↔PF11g`, `PF12b↔PF12g`, `PF14c↔PF14h`, `PF15c↔PF15g`
- **Strict 2×2 dissociation grids (2):** `PF13` (`PF13a/b/e/f`, `cue_alignment × mention_order`), `PF16` (`PF16a/b/e/f`, `cue_alignment × mention_order`)

---

## Skill 1: `waterproof_vs_porous_and_absorbent` (`PF01a–PF04g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model distinguishes waterproof non-porous materials from porous absorbent materials—waterproof barriers shed rain, leave drops beading on top, and contain liquids cleanly, whereas porous fabrics, papers, sponges, and unglazed ceramics soak up moisture and let liquids seep through.*

### Sub-scenario 1.1: `shedding_rain_and_spills` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Non-porous sheets (`vinyl tarp`, `rubber`, `plastic wrap`) shed rain and spills to keep what lies beneath dry, whereas porous fabrics (`cotton cloth`, `burlap`, `felt`, `cheesecloth`) let water soak straight through.*

### PF01a (`shedding_rain_and_spills` | `vinyl_tarp_vs_cotton_cloth_pack` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Rain pelts a vinyl tarp draped over a dry camp pack.
- **C2:** Rain pelts cotton cloth draped over a dry camp pack.
- **T1:** The pack stays dry underneath.
- **T2:** The pack gets wet underneath.
- **Notes:** 11w / 10w; 5w / 5w. Outdoors baseline contrasting waterproof vinyl tarp vs porous cotton cloth; parent for passive `PF01f`.

### PF01b (`shedding_rain_and_spills` | `plastic_wrap_vs_cheesecloth_bowl` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya pours water over plastic wrap stretched across a dry bowl.
- **C2:** Maya pours water over cheesecloth stretched across a dry bowl.
- **T1:** Water pools on top of the cover.
- **T2:** Water drips straight into the bowl.
- **Notes:** 11w / 10w; 7w / 6w. Household baseline contrasting impermeable plastic wrap vs open-weave cheesecloth; parent for `PF01g`.

### PF01c (`shedding_rain_and_spills` | `rubber_vs_felt_downpour` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** During a downpour, Leo holds a sheet of rubber overhead.
- **C2:** During a downpour, Leo holds a sheet of felt overhead.
- **T1:** Rain runs off the edges.
- **T2:** Rain soaks right through onto Leo.
- **Notes:** 10w / 10w; 5w / 6w. Street-rain baseline contrasting waterproof rubber vs porous felt.

### PF01d (`shedding_rain_and_spills` | `aprons_rubber_vs_burlap_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Water splashes two aprons: the red apron is rubber and the blue apron is burlap.
- **C2:** Water splashes two aprons: the blue apron is rubber and the red apron is burlap.
- **T1:** Water leaks through the blue apron.
- **T2:** Water leaks through the red apron.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) contrasting rubber vs burlap aprons; parent for `PF01e`.

### PF01e (`shedding_rain_and_spills` | `aprons_rubber_vs_burlap_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=PF01d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Water splashes two aprons: the blue apron is burlap and the red apron is rubber.
- **C2:** Water splashes two aprons: the red apron is burlap and the blue apron is rubber.
- **T1:** Water leaks through the blue apron.
- **T2:** Water leaks through the red apron.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `PF01d`, preserving every word while naming the porous burlap apron first.

### PF01f (`shedding_rain_and_spills` | `vinyl_tarp_vs_cotton_cloth_pack` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=PF01a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A vinyl tarp draped over a dry camp pack is pelted by rain.
- **C2:** Cotton cloth draped over a dry camp pack is pelted by rain.
- **T1:** The pack stays dry underneath.
- **T2:** The pack gets wet underneath.
- **Notes:** 13w / 12w; 5w / 5w. Matched passive-voice twin of `PF01a` holding targets fixed.

### PF01g (`shedding_rain_and_spills` | `plastic_wrap_vs_cheesecloth_bowl` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=PF01b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya pours water over plastic wrap stretched across a dry bowl.
- **C2:** Maya pours water over cheesecloth stretched across a dry bowl.
- **T1:** The cover holds water above.
- **T2:** Liquid runs through below.
- **Notes:** 11w / 10w; 5w / 4w. Matched target-synonym twin of `PF01b` holding contexts fixed.

---

### Sub-scenario 1.2: `soaking_up_vs_beading_on_top` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Porous absorbent solids (`foam sponge`, `paper towel`, `brick`, `pumice`) draw spilled liquid into their pores, whereas non-porous surfaces (`silicone`, `glass`, `soft wax`, `hard plastic`) leave liquid beading or pooling outside.*

### PF02a (`soaking_up_vs_beading_on_top` | `foam_sponge_vs_silicone_milk` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora presses a dry foam sponge onto a spill of milk.
- **C2:** Nora presses a silicone pad onto a spill of milk.
- **T1:** The milk absorbs into the material.
- **T2:** The milk pools around the outside.
- **Notes:** 11w / 10w; 6w / 6w. Household spill baseline contrasting absorbent foam sponge vs non-porous silicone; parent for `PF02e`.

### PF02b (`soaking_up_vs_beading_on_top` | `brick_vs_glass_raindrops` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Raindrops land on a dry brick resting on a porch step.
- **C2:** Raindrops land on a glass pane resting on a porch step.
- **T1:** Moisture sinks into the surface.
- **T2:** Drops bead across the surface.
- **Notes:** 11w / 11w; 5w / 5w. Porch-rain baseline contrasting porous brick vs non-porous glass with zero context negation; parent for `PF02f`.

### PF02c (`soaking_up_vs_beading_on_top` | `paper_towel_vs_soft_wax_juice` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Eli presses paper towel against spilled apple juice on a bench.
- **C2:** Eli presses soft wax against spilled apple juice on a bench.
- **T1:** The juice wicks up right away.
- **T2:** The juice smears across the top.
- **Notes:** 11w / 11w; 6w / 6w. Matched-article baseline contrasting absorbent paper towel vs water-repellent soft wax.

### PF02d (`soaking_up_vs_beading_on_top` | `blocks_pumice_vs_hard_plastic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Dipped in cooking oil, the tan block is pumice and the gray block is hard plastic.
- **C2:** Dipped in cooking oil, the gray block is pumice and the tan block is hard plastic.
- **T1:** The tan block sucks in oil.
- **T2:** The gray block sucks in oil.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting porous pumice vs non-porous hard plastic; parent for `PF02g`.

### PF02e (`soaking_up_vs_beading_on_top` | `foam_sponge_vs_silicone_milk` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PF02a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora sets a dry foam sponge down over spilled milk.
- **C2:** Nora sets a silicone pad down over spilled milk.
- **T1:** The milk absorbs into the material.
- **T2:** The milk pools around the outside.
- **Notes:** 10w / 9w; 6w / 6w. Matched synonym-predicate twin of `PF02a` holding targets fixed.

### PF02f (`soaking_up_vs_beading_on_top` | `brick_vs_glass_raindrops` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PF02b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Raindrops land on a dry brick resting on a porch step.
- **C2:** Raindrops land on a glass pane resting on a porch step.
- **T1:** Raindrops do not sit on top.
- **T2:** Moisture does not sink inside.
- **Notes:** 11w / 11w; 6w / 5w. Matched negated-target twin of `PF02b` with zero negation in contexts.

### PF02g (`soaking_up_vs_beading_on_top` | `blocks_pumice_vs_hard_plastic_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PF02d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Dipped in cooking oil, the tan block is pumice and the gray block is hard plastic.
- **C2:** Dipped in cooking oil, the gray block is pumice and the tan block is hard plastic.
- **T1:** Oil slides off the gray block.
- **T2:** Oil slides off the tan block.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-polarity converse of `PF02d` querying the hard plastic block on identical contexts.

---

### Sub-scenario 1.3: `liquid_containment_and_linings` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Waterproof vessels and wraps (`ceramic`, `hard plastic`, `aluminum foil`, `plastic wrap`) hold liquid cleanly or shield wrapped goods from moisture, whereas porous walls and wraps (`unglazed clay`, `cardboard`, `tissue paper`, `paper towel`) let wetness bleed through.*

### PF03a (`liquid_containment_and_linings` | `ceramic_vs_unglazed_clay_pot` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tara fills a ceramic pot with water and sets it on a counter.
- **C2:** Tara fills an unglazed clay pot with water and sets it on a counter.
- **T1:** The outer wall remains dry.
- **T2:** Dampness sweats through the wall.
- **Notes:** 13w / 14w; 5w / 5w. Household vessel baseline contrasting glazed ceramic vs porous unglazed clay; parent for `PF03e`.

### PF03b (`liquid_containment_and_linings` | `hard_plastic_vs_cardboard_oil` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen empties cooking oil into a hard plastic tub on a bench.
- **C2:** Owen empties cooking oil into a cardboard box on a bench.
- **T1:** The walls contain the oil cleanly.
- **T2:** Oil stains and seeps through.
- **Notes:** 12w / 11w; 6w / 5w. Workshop containment baseline contrasting hard plastic vs cardboard with zero context negation; parent for `PF03f`.

### PF03c (`liquid_containment_and_linings` | `aluminum_foil_vs_tissue_paper_bench` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben spreads aluminum foil over a wet park bench before sitting down.
- **C2:** Ben spreads tissue paper over a wet park bench before sitting down.
- **T1:** The sheet shields his clothes.
- **T2:** Wetness bleeds straight onto him.
- **Notes:** 12w / 12w; 5w / 5w. Park-bench liner contrast between waterproof aluminum foil vs absorbent tissue paper; parent for past-tense `PF03g`.

### PF03d (`liquid_containment_and_linings` | `wraps_plastic_wrap_vs_paper_towel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Resting in shallow water, the green parcel uses plastic wrap and the gold parcel uses paper towel.
- **C2:** Resting in shallow water, the gold parcel uses plastic wrap and the green parcel uses paper towel.
- **T1:** The green parcel stays dry inside.
- **T2:** The gold parcel stays dry inside.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting plastic wrap vs paper towel parcels; parent for `PF03h`.

### PF03e (`liquid_containment_and_linings` | `ceramic_vs_unglazed_clay_pot` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PF03a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tara pours water into a ceramic pot and leaves it on a shelf.
- **C2:** Tara pours water into an unglazed clay pot and leaves it on a shelf.
- **T1:** The outer wall remains dry.
- **T2:** Dampness sweats through the wall.
- **Notes:** 13w / 14w; 5w / 5w. Matched synonym-predicate twin of `PF03a` holding targets fixed.

### PF03f (`liquid_containment_and_linings` | `hard_plastic_vs_cardboard_oil` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PF03b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Owen empties cooking oil into a hard plastic tub on a bench.
- **C2:** Owen empties cooking oil into a cardboard box on a bench.
- **T1:** Oil does not bleed through.
- **T2:** The walls do not hold cleanly.
- **Notes:** 12w / 11w; 5w / 6w. Matched negated-target twin of `PF03b` with zero negation in contexts.

### PF03g (`liquid_containment_and_linings` | `aluminum_foil_vs_tissue_paper_bench` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PF03c` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben spread aluminum foil over a wet park bench before sitting down.
- **C2:** Ben spread tissue paper over a wet park bench before sitting down.
- **T1:** The sheet shielded his clothes.
- **T2:** Wetness bled straight onto him.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense twin of `PF03c`.

### PF03h (`liquid_containment_and_linings` | `wraps_plastic_wrap_vs_paper_towel_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PF03d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Resting in shallow water, the green parcel uses plastic wrap and the gold parcel uses paper towel.
- **C2:** Resting in shallow water, the gold parcel uses plastic wrap and the green parcel uses paper towel.
- **T1:** Water soaks into the gold parcel.
- **T2:** Water soaks into the green parcel.
- **Notes:** 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF03d` querying the paper towel parcel on identical contexts.

---

### Sub-scenario 1.4: `reverse_waterproof_or_absorbent` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether liquid runs off and beads on top of a material or soaks and drips through reveals whether the material is waterproof or porous.*

### PF04a (`reverse_waterproof_or_absorbent` | `rain_firewood_sheet_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** When rain hits a sheet over firewood, water runs right off and the logs stay dry.
- **C2:** When rain hits a sheet over firewood, water drips straight through and soaks the logs.
- **T1:** The cover uses vinyl tarp.
- **T2:** The cover uses cotton cloth.
- **Notes:** 16w / 15w; 5w / 5w. Reverse substance diagnosis omitting `"waterproof"`/`"porous"` from targets; parent for `PF04f`.

### PF04b (`reverse_waterproof_or_absorbent` | `spilled_vinegar_pad_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Pressed onto spilled vinegar, a dry pad absorbs the puddle and grows heavy.
- **C2:** Pressed onto spilled vinegar, a dry pad leaves the puddle untouched on the counter.
- **T1:** The pad consists of foam sponge.
- **T2:** The pad consists of silicone.
- **Notes:** 13w / 14w; 6w / 5w. Reverse substance diagnosis from absorption vs beading; parent for past-tense `PF04g`.

### PF04c (`reverse_waterproof_or_absorbent` | `stretched_sheet_water_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Poured onto a pinned sheet, water pools on top and leaves the bench dry.
- **C2:** Poured onto a pinned sheet, water passes right through and wets the bench.
- **T1:** The sheet resists moisture.
- **T2:** The sheet lets moisture seep.
- **Notes:** 14w / 13w; 4w / 5w. Anonymous-substance reverse diagnostic on stretched waterproof vs porous sheet.

### PF04d (`reverse_waterproof_or_absorbent` | `slabs_rain_soak_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Sprayed with water, the brown slab darkens as moisture sinks in while the gray slab sheds drops.
- **C2:** Sprayed with water, the gray slab darkens as moisture sinks in while the brown slab sheds drops.
- **T1:** The brown slab contains pores.
- **T2:** The gray slab contains pores.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `PF04e`.

### PF04e (`reverse_waterproof_or_absorbent` | `slabs_rain_soak_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=PF04d` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** Sprayed with water, the gray slab sheds drops while the brown slab darkens as moisture sinks in.
- **C2:** Sprayed with water, the brown slab sheds drops while the gray slab darkens as moisture sinks in.
- **T1:** The brown slab contains pores.
- **T2:** The gray slab contains pores.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `PF04d`, preserving every word while naming the porous slab second.

### PF04f (`reverse_waterproof_or_absorbent` | `rain_firewood_sheet_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=PF04a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** When rain hits a sheet over firewood, water runs right off and the logs stay dry.
- **C2:** When rain hits a sheet over firewood, water drips straight through and soaks the logs.
- **T1:** Vinyl tarp forms the cover.
- **T2:** Cotton cloth forms the cover.
- **Notes:** 16w / 15w; 5w / 5w. Matched target-synonym twin of `PF04a` holding contexts fixed.

### PF04g (`reverse_waterproof_or_absorbent` | `spilled_vinegar_pad_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=PF04b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Pressed onto spilled vinegar, a dry pad absorbed the puddle and grew heavy.
- **C2:** Pressed onto spilled vinegar, a dry pad left the puddle untouched on the counter.
- **T1:** The pad consisted of foam sponge.
- **T2:** The pad consisted of silicone.
- **Notes:** 13w / 14w; 6w / 5w. Matched past-tense twin of `PF04b`.

---

## Skill 2: `mesh_sieve_and_filtration` (`PF05a–PF08g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests size-selective passage through porous screens, sieves, cloths, and filter papers—separating liquids from solids, sifting fine dry powders from coarse particulates, matching filter pore fineness to particle size, and diagnosing hidden substances or filter grades from filtration outcomes.*

### Sub-scenario 2.1: `separating_liquids_from_solids` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Continuous liquids (`water`, `black coffee`, `clear broth`, `apple juice`) drain straight through strainers and fine filters (`wire mesh`, `coffee filter`, `cheesecloth`), whereas discrete solids (`gravel`, `dry coffee grounds`, `dry pasta`, `plastic beads`) stay trapped above.*

### PF05a (`separating_liquids_from_solids` | `water_vs_gravel_wire_mesh` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sam pours water onto a wire mesh screen over a bucket.
- **C2:** Sam pours gravel onto a wire mesh screen over a bucket.
- **T1:** The bucket catches the pour.
- **T2:** The screen catches the pour.
- **Notes:** 11w / 11w; 5w / 5w. Outdoors baseline contrasting liquid water vs coarse gravel over wire mesh with neutral minimal-pair targets; parent for passive `PF05f`.

### PF05b (`separating_liquids_from_solids` | `black_coffee_vs_grounds_filter` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora tips black coffee into a coffee filter over a mug.
- **C2:** Nora tips dry coffee grounds into a coffee filter over a mug.
- **T1:** The mug fills underneath.
- **T2:** The mug stays empty underneath.
- **Notes:** 11w / 12w; 4w / 5w. Fine-filter liquid vs solid baseline with zero lexical overlap in targets; parent for `PF05g`.

### PF05c (`separating_liquids_from_solids` | `clear_broth_vs_dry_pasta_cheesecloth` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya ladles clear broth onto cheesecloth laid across a pot.
- **C2:** Maya ladles dry pasta onto cheesecloth laid across a pot.
- **T1:** The pot collects the portion.
- **T2:** The cheesecloth traps the portion.
- **Notes:** 10w / 10w; 5w / 5w. Kitchen cheesecloth straining baseline contrasting liquid broth vs rigid dry pasta.

### PF05d (`separating_liquids_from_solids` | `cups_juice_vs_beads_colander_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tipped into a colander, the red cup holds apple juice and the blue cup holds plastic beads.
- **C2:** Tipped into a colander, the blue cup holds apple juice and the red cup holds plastic beads.
- **T1:** The red cup empties through the colander.
- **T2:** The blue cup empties through the colander.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) contrasting apple juice vs plastic beads in a colander; parent for `PF05e`.

### PF05e (`separating_liquids_from_solids` | `cups_juice_vs_beads_colander_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=PF05d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tipped into a colander, the blue cup holds plastic beads and the red cup holds apple juice.
- **C2:** Tipped into a colander, the red cup holds plastic beads and the blue cup holds apple juice.
- **T1:** The red cup empties through the colander.
- **T2:** The blue cup empties through the colander.
- **Notes:** 17w / 17w; 7w / 7w. Strict mention-order twin of `PF05d`, preserving every word while naming the plastic beads cup first.

### PF05f (`separating_liquids_from_solids` | `water_vs_gravel_wire_mesh` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=PF05a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Water is poured by Sam onto a wire mesh screen over a bucket.
- **C2:** Gravel is poured by Sam onto a wire mesh screen over a bucket.
- **T1:** The bucket catches the pour.
- **T2:** The screen catches the pour.
- **Notes:** 13w / 13w; 5w / 5w. Matched passive-voice twin of `PF05a` holding targets fixed.

### PF05g (`separating_liquids_from_solids` | `black_coffee_vs_grounds_filter` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=PF05b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora tips black coffee into a coffee filter over a mug.
- **C2:** Nora tips dry coffee grounds into a coffee filter over a mug.
- **T1:** The load drains into the mug.
- **T2:** The load stays inside the filter.
- **Notes:** 11w / 12w; 6w / 6w. Matched target-synonym twin of `PF05b` holding contexts fixed.

---

### Sub-scenario 2.2: `sifting_fine_from_coarse_dry_solids` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Dry sieves and wire meshes sort dry granular materials strictly by grain size—fine powders and sand (`flour`, `dry sand`, `chalk dust`, `powdered sugar`) drop through the openings while coarse particulates (`dried beans`, `wood chips`, `gravel`, `dried lentils`) stay caught on top.*

### PF06a (`sifting_fine_from_coarse_dry_solids` | `flour_vs_dried_beans_sieve` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli shakes flour inside a kitchen sieve over a tray.
- **C2:** Eli shakes dried beans inside a kitchen sieve over a tray.
- **T1:** The batch drops onto the tray.
- **T2:** The batch stays in the sieve.
- **Notes:** 10w / 11w; 6w / 6w. Dry kitchen sifting baseline contrasting fine flour vs coarse dried beans; parent for `PF06e`.

### PF06b (`sifting_fine_from_coarse_dry_solids` | `dry_sand_vs_wood_chips_grate` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Tara sweeps dry sand across a wire mesh grate over a bin.
- **C2:** Tara sweeps wood chips across a wire mesh grate over a bin.
- **T1:** The pile settles into the bin.
- **T2:** The pile remains on the grate.
- **Notes:** 12w / 12w; 6w / 6w. Workshop sorting baseline contrasting dry sand vs wood chips with zero context negation; parent for `PF06f`.

### PF06c (`sifting_fine_from_coarse_dry_solids` | `chalk_dust_vs_gravel_grate` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Leo pushes a mound of chalk dust across a drain grate over a pan.
- **C2:** Leo pushes a mound of gravel across a drain grate over a pan.
- **T1:** The mound slips into the pan.
- **T2:** The mound stops on the grate.
- **Notes:** 14w / 13w; 6w / 6w. Street-work dry-sorting baseline contrasting fine chalk dust vs coarse gravel on a drain grate.

### PF06d (`sifting_fine_from_coarse_dry_solids` | `baskets_sugar_vs_lentils_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken in strainer baskets, the tan basket holds powdered sugar and the gray basket holds dried lentils.
- **C2:** Shaken in strainer baskets, the gray basket holds powdered sugar and the tan basket holds dried lentils.
- **T1:** The tan basket empties below.
- **T2:** The gray basket empties below.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`tan` ↔ `gray`) contrasting powdered sugar vs dried lentils; parent for `PF06g`.

### PF06e (`sifting_fine_from_coarse_dry_solids` | `flour_vs_dried_beans_sieve` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PF06a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli taps flour in a kitchen sieve above a tray.
- **C2:** Eli taps dried beans in a kitchen sieve above a tray.
- **T1:** The batch drops onto the tray.
- **T2:** The batch stays in the sieve.
- **Notes:** 10w / 11w; 6w / 6w. Matched synonym-predicate twin of `PF06a` holding targets fixed.

### PF06f (`sifting_fine_from_coarse_dry_solids` | `dry_sand_vs_wood_chips_grate` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PF06b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Tara sweeps dry sand across a wire mesh grate over a bin.
- **C2:** Tara sweeps wood chips across a wire mesh grate over a bin.
- **T1:** The grate does not block the pile.
- **T2:** The bin does not catch the pile.
- **Notes:** 12w / 12w; 7w / 7w. Matched negated-target twin of `PF06b` with zero negation in contexts.

### PF06g (`sifting_fine_from_coarse_dry_solids` | `baskets_sugar_vs_lentils_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PF06d` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken in strainer baskets, the tan basket holds powdered sugar and the gray basket holds dried lentils.
- **C2:** Shaken in strainer baskets, the gray basket holds powdered sugar and the tan basket holds dried lentils.
- **T1:** The gray basket retains its load.
- **T2:** The tan basket retains its load.
- **Notes:** 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF06d` querying the retained basket on identical contexts.

---

### Sub-scenario 2.3: `matching_filter_fineness_to_particles` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Holding a fine or murky load fixed (`muddy water`, `table salt`, `cornstarch`, `flour`), fine filters and tight weaves (`coffee filter`, `cotton cloth`, `paper towel`) catch the particles, whereas coarse open barriers (`wire mesh`, `burlap`, `cheesecloth`) let them slip through.*

### PF07a (`matching_filter_fineness_to_particles` | `muddy_water_filter_vs_mesh` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen pours muddy water through a coffee filter into a jar.
- **C2:** Owen pours muddy water through wire mesh into a jar.
- **T1:** Grit stays trapped above the jar.
- **T2:** Grit slips down into the jar.
- **Notes:** 11w / 10w; 6w / 6w. Fine-filter vs open-mesh baseline on muddy water; parent for `PF07e`.

### PF07b (`matching_filter_fineness_to_particles` | `table_salt_cotton_vs_burlap` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ben dumps table salt onto cotton cloth taped across a bowl.
- **C2:** Ben dumps table salt onto burlap taped across a bowl.
- **T1:** Salt catches on the top.
- **T2:** Salt trickles into the bowl.
- **Notes:** 11w / 10w; 5w / 5w. Tight cotton cloth vs open-weave burlap on table salt with zero context negation; parent for `PF07f`.

### PF07c (`matching_filter_fineness_to_particles` | `cornstarch_paper_towel_vs_cheesecloth` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ava shakes cornstarch over paper towel laid across a plate.
- **C2:** Ava shakes cornstarch over cheesecloth laid across a plate.
- **T1:** The plate remains clean below.
- **T2:** Cornstarch coats the plate below.
- **Notes:** 10w / 9w; 5w / 5w. Household powder filtration contrasting dense paper towel vs open cheesecloth; parent for past-tense `PF07g`.

### PF07d (`matching_filter_fineness_to_particles` | `sacks_flour_canvas_vs_burlap_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Loaded with flour on a cart, the green sack is canvas and the gold sack is burlap.
- **C2:** Loaded with flour on a cart, the gold sack is canvas and the green sack is burlap.
- **T1:** The gold sack leaks flour.
- **T2:** The green sack leaks flour.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`green` ↔ `gold`) contrasting tight canvas vs open-weave burlap flour sacks; parent for `PF07h`.

### PF07e (`matching_filter_fineness_to_particles` | `muddy_water_filter_vs_mesh` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PF07a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen tips muddy water across a coffee filter over a jar.
- **C2:** Owen tips muddy water across wire mesh over a jar.
- **T1:** Grit stays trapped above the jar.
- **T2:** Grit slips down into the jar.
- **Notes:** 11w / 10w; 6w / 6w. Matched synonym-predicate twin of `PF07a` holding targets fixed.

### PF07f (`matching_filter_fineness_to_particles` | `table_salt_cotton_vs_burlap` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PF07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ben dumps table salt onto cotton cloth taped across a bowl.
- **C2:** Ben dumps table salt onto burlap taped across a bowl.
- **T1:** Salt does not pass through.
- **T2:** Salt does not stay above.
- **Notes:** 11w / 10w; 5w / 5w. Matched negated-target twin of `PF07b` with zero negation in contexts.

### PF07g (`matching_filter_fineness_to_particles` | `cornstarch_paper_towel_vs_cheesecloth` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PF07c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ava shook cornstarch over paper towel laid across a plate.
- **C2:** Ava shook cornstarch over cheesecloth laid across a plate.
- **T1:** The plate remained clean below.
- **T2:** Cornstarch coated the plate below.
- **Notes:** 10w / 9w; 5w / 5w. Matched past-tense twin of `PF07c`.

### PF07h (`matching_filter_fineness_to_particles` | `sacks_flour_canvas_vs_burlap_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PF07d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Loaded with flour on a cart, the green sack is canvas and the gold sack is burlap.
- **C2:** Loaded with flour on a cart, the gold sack is canvas and the green sack is burlap.
- **T1:** The green sack holds flour.
- **T2:** The gold sack holds flour.
- **Notes:** 17w / 17w; 5w / 5w. Matched target-polarity converse of `PF07d` querying the canvas sack on identical contexts.

---

### Sub-scenario 2.4: `reverse_sieve_or_filter_diagnosis` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether a poured load passes through a sieve, clears up muddy water, or stays trapped on top reveals either the hidden grain size of the substance or the pore fineness of the filter.*

### PF08a (`reverse_sieve_or_filter_diagnosis` | `sifter_flour_vs_beans_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken in a kitchen sifter, the scoop drops straight into the bowl below.
- **C2:** Shaken in a kitchen sifter, the scoop stays trapped inside the sifter.
- **T1:** The scoop holds flour.
- **T2:** The scoop holds dried beans.
- **Notes:** 13w / 12w; 4w / 5w. Reverse substance diagnosis from kitchen sifter pass-through; parent for `PF08f`.

### PF08b (`reverse_sieve_or_filter_diagnosis` | `muddy_water_liner_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Muddy water poured through a liner drips clear while grit coats the top.
- **C2:** Muddy water poured through a liner drips murky with grit mixed inside.
- **T1:** The liner uses a coffee filter.
- **T2:** The liner uses wire mesh.
- **Notes:** 13w / 12w; 6w / 5w. Reverse filter diagnosis from filtrate clarity; parent for past-tense `PF08g`.

### PF08c (`reverse_sieve_or_filter_diagnosis` | `screen_openings_fine_grains_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Rattled with fine dry grains, a screen lets every grain drop into the bin.
- **C2:** Rattled with fine dry grains, a screen traps every grain on the top.
- **T1:** The screen has wide openings.
- **T2:** The screen has tiny openings.
- **Notes:** 14w / 13w; 5w / 5w. Anonymous-substance reverse diagnostic inferring screen opening size from fine-grain retention.

### PF08d (`reverse_sieve_or_filter_diagnosis` | `garden_screen_piles_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=granular` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Scooped onto a garden screen, the brown pile drops through while the gray pile stays on top.
- **C2:** Scooped onto a garden screen, the gray pile drops through while the brown pile stays on top.
- **T1:** The brown pile consists of finer grains.
- **T2:** The gray pile consists of finer grains.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `PF08e`.

### PF08e (`reverse_sieve_or_filter_diagnosis` | `garden_screen_piles_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=PF08d` | `matter_class=granular` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Scooped onto a garden screen, the gray pile stays on top while the brown pile drops through.
- **C2:** Scooped onto a garden screen, the brown pile stays on top while the gray pile drops through.
- **T1:** The brown pile consists of finer grains.
- **T2:** The gray pile consists of finer grains.
- **Notes:** 17w / 17w; 7w / 7w. Strict mention-order twin of `PF08d`, preserving every word while naming the retained pile first.

### PF08f (`reverse_sieve_or_filter_diagnosis` | `sifter_flour_vs_beans_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=PF08a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken in a kitchen sifter, the scoop drops straight into the bowl below.
- **C2:** Shaken in a kitchen sifter, the scoop stays trapped inside the sifter.
- **T1:** Flour fills the scoop.
- **T2:** Dried beans fill the scoop.
- **Notes:** 13w / 12w; 4w / 5w. Matched target-synonym twin of `PF08a` holding contexts fixed.

### PF08g (`reverse_sieve_or_filter_diagnosis` | `muddy_water_liner_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=PF08b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Muddy water poured through a liner dripped clear while grit coated the top.
- **C2:** Muddy water poured through a liner dripped murky with grit mixed inside.
- **T1:** The liner used a coffee filter.
- **T2:** The liner used wire mesh.
- **Notes:** 13w / 12w; 6w / 5w. Matched past-tense twin of `PF08b`.

---

## Skill 3: `airtight_vs_breathable_barriers` (`PF09a–PF12g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests gas, aerosol, and vapor permeability across materials—whether airtight sheets, films, and walls hold inflated air, block breath, smoke, fog, and exhaust, and trap odors and steam, whereas breathable fabrics, papers, meshes, and cardboard let them pass through.*

### Sub-scenario 3.1: `holding_inflated_air_and_gas` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Airtight pouches, sleeves, and cushions (`rubber`, `vinyl tarp`, `silicone`) retain blown `breath` or pumped `air` and stay firm, whereas breathable fabric walls (`cotton cloth`, `burlap`, `felt`, `cheesecloth`) let gas leak right out.*

### PF09a (`holding_inflated_air_and_gas` | `rubber_vs_cotton_cloth_pouch` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sam blows breath into a rubber pouch and pinches the neck shut.
- **C2:** Sam blows breath into a cotton cloth pouch and pinches the neck shut.
- **T1:** The pouch stays inflated.
- **T2:** The pouch quickly deflates.
- **Notes:** 12w / 13w; 4w / 4w. Pressurized breath containment contrasting airtight rubber vs breathable cotton cloth; parent for passive `PF09f`.

### PF09b (`holding_inflated_air_and_gas` | `rubber_vs_burlap_sleeve_pump` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Maya pumps air into a rubber sleeve clamped shut at the far end.
- **C2:** Maya pumps air into a burlap sleeve clamped shut at the far end.
- **T1:** The sleeve grows firm.
- **T2:** The sleeve remains limp.
- **Notes:** 13w / 13w; 4w / 4w. Workshop pump baseline contrasting airtight rubber vs porous burlap sleeve; parent for `PF09g`.

### PF09c (`holding_inflated_air_and_gas` | `vinyl_tarp_vs_felt_cushion` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen fills a vinyl tarp cushion with air and latches the valve.
- **C2:** Owen fills a felt cushion with air and latches the valve.
- **T1:** The cushion holds its air.
- **T2:** The cushion loses its air.
- **Notes:** 12w / 11w; 5w / 5w. Camp air-cushion baseline contrasting airtight vinyl tarp vs breathable felt.

### PF09d (`holding_inflated_air_and_gas` | `bags_silicone_vs_cheesecloth_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Pumped with air at a stand, the red bag is silicone and the blue bag is cheesecloth.
- **C2:** Pumped with air at a stand, the blue bag is silicone and the red bag is cheesecloth.
- **T1:** The red bag keeps its air.
- **T2:** The blue bag keeps its air.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) contrasting silicone vs cheesecloth air bags; parent for `PF09e`.

### PF09e (`holding_inflated_air_and_gas` | `bags_silicone_vs_cheesecloth_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=PF09d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Pumped with air at a stand, the blue bag is cheesecloth and the red bag is silicone.
- **C2:** Pumped with air at a stand, the red bag is cheesecloth and the blue bag is silicone.
- **T1:** The red bag keeps its air.
- **T2:** The blue bag keeps its air.
- **Notes:** 17w / 17w; 6w / 6w. Strict mention-order twin of `PF09d`, preserving every word while naming the cheesecloth bag first.

### PF09f (`holding_inflated_air_and_gas` | `rubber_vs_cotton_cloth_pouch` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=PF09a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Breath is blown by Sam into a rubber pouch with its neck pinched shut.
- **C2:** Breath is blown by Sam into a cotton cloth pouch with its neck pinched shut.
- **T1:** The pouch stays inflated.
- **T2:** The pouch quickly deflates.
- **Notes:** 14w / 15w; 4w / 4w. Matched passive-voice twin of `PF09a` holding targets fixed.

### PF09g (`holding_inflated_air_and_gas` | `rubber_vs_burlap_sleeve_pump` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=PF09b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Maya pumps air into a rubber sleeve clamped shut at the far end.
- **C2:** Maya pumps air into a burlap sleeve clamped shut at the far end.
- **T1:** Air builds up inside.
- **T2:** Air leaks right out.
- **Notes:** 13w / 13w; 4w / 4w. Matched target-synonym twin of `PF09b` holding contexts fixed.

---

### Sub-scenario 3.2: `blocking_airflow_and_smoke` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Non-porous sheets and panes (`plastic wrap`, `vinyl tarp`, `glass`, `hard plastic`) block open-path `breath`, `smoke`, `exhaust`, and `fog`, whereas breathable barriers (`cotton cloth`, `cheesecloth`, `wire mesh`) let them pass straight through.*

### PF10a (`blocking_airflow_and_smoke` | `plastic_wrap_vs_cotton_tube_breath` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo blows breath down a tube fitted with plastic wrap at the end.
- **C2:** Leo blows breath down a tube fitted with cotton cloth at the end.
- **T1:** Breath stops at the end.
- **T2:** Breath passes through the end.
- **Notes:** 13w / 13w; 5w / 5w. Open-path airflow baseline contrasting plastic wrap vs cotton cloth; parent for `PF10e`.

### PF10b (`blocking_airflow_and_smoke` | `vinyl_tarp_vs_cheesecloth_smoke` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Campfire smoke drifts against a tent flap made of vinyl tarp.
- **C2:** Campfire smoke drifts against a tent flap made of cheesecloth.
- **T1:** Smoke stays outside the tent.
- **T2:** Smoke enters the tent.
- **Notes:** 11w / 10w; 5w / 4w. Campfire smoke barrier baseline contrasting vinyl tarp vs cheesecloth with zero context negation; parent for `PF10f`.

### PF10c (`blocking_airflow_and_smoke` | `glass_vs_wire_mesh_exhaust` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Bus exhaust drifts toward a booth window made of glass.
- **C2:** Bus exhaust drifts toward a booth window made of wire mesh.
- **T1:** The window blocks the exhaust.
- **T2:** The window admits the exhaust.
- **Notes:** 10w / 11w; 5w / 5w. Transit-booth exhaust contrast between solid glass vs open wire mesh.

### PF10d (`blocking_airflow_and_smoke` | `shutters_plastic_vs_mesh_fog_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In thick dock fog, the tan shutter is hard plastic and the gray shutter is wire mesh.
- **C2:** In thick dock fog, the gray shutter is hard plastic and the tan shutter is wire mesh.
- **T1:** Fog seeps past the gray shutter.
- **T2:** Fog seeps past the tan shutter.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting hard plastic vs wire mesh dock shutters; parent for `PF10g`.

### PF10e (`blocking_airflow_and_smoke` | `plastic_wrap_vs_cotton_tube_breath` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PF10a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo puffs breath into a tube covered by plastic wrap at the end.
- **C2:** Leo puffs breath into a tube covered by cotton cloth at the end.
- **T1:** Breath stops at the end.
- **T2:** Breath passes through the end.
- **Notes:** 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `PF10a` holding targets fixed.

### PF10f (`blocking_airflow_and_smoke` | `vinyl_tarp_vs_cheesecloth_smoke` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PF10b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Campfire smoke drifts against a tent flap made of vinyl tarp.
- **C2:** Campfire smoke drifts against a tent flap made of cheesecloth.
- **T1:** Smoke does not enter the tent.
- **T2:** The flap does not block smoke.
- **Notes:** 11w / 10w; 6w / 6w. Matched negated-target twin of `PF10b` with zero negation in contexts.

### PF10g (`blocking_airflow_and_smoke` | `shutters_plastic_vs_mesh_fog_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PF10d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In thick dock fog, the tan shutter is hard plastic and the gray shutter is wire mesh.
- **C2:** In thick dock fog, the gray shutter is hard plastic and the tan shutter is wire mesh.
- **T1:** The tan shutter shuts out fog.
- **T2:** The gray shutter shuts out fog.
- **Notes:** 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF10d` querying the hard plastic shutter on identical contexts.

---

### Sub-scenario 3.3: `trapping_odors_and_vapors` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Non-porous wraps, lids, and canisters (`aluminum foil`, `plastic wrap`, `silicone`, `glass`) trap invisible `cooking aroma`, `mint scent`, `water vapor`, and `perfume vapor` inside, whereas porous covers (`paper towel`, `tissue paper`, `coffee filter`, `cardboard`) let them escape.*

### PF11a (`trapping_odors_and_vapors` | `foil_vs_paper_towel_aroma` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora covers a pot of spiced stew tightly with aluminum foil.
- **C2:** Nora covers a pot of spiced stew tightly with paper towel.
- **T1:** Cooking aroma stays inside the pot.
- **T2:** Cooking aroma escapes from the pot.
- **Notes:** 11w / 11w; 6w / 6w. Kitchen aroma containment contrasting aluminum foil vs paper towel; parent for `PF11e`.

### PF11b (`trapping_odors_and_vapors` | `plastic_wrap_vs_tissue_mint` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ava folds a minty soap bar snug inside plastic wrap.
- **C2:** Ava folds a minty soap bar snug inside tissue paper.
- **T1:** Mint scent remains inside the wrap.
- **T2:** Mint scent spreads beyond the wrap.
- **Notes:** 10w / 10w; 6w / 6w. Scent-barrier baseline contrasting plastic wrap vs tissue paper with zero context negation; parent for `PF11f`.

### PF11c (`trapping_odors_and_vapors` | `silicone_vs_coffee_filter_vapor` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Ben presses a silicone lid snugly onto a steaming camp mug.
- **C2:** Ben presses a coffee filter snugly onto a steaming camp mug.
- **T1:** Water vapor collects under the top.
- **T2:** Water vapor rises through the top.
- **Notes:** 11w / 11w; 6w / 6w. Steam-containment contrast between silicone lid vs porous coffee filter; parent for past-tense `PF11g`.

### PF11d (`trapping_odors_and_vapors` | `canisters_glass_vs_cardboard_perfume_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Holding perfume vapor on a shelf, the green canister is glass and the gold canister is cardboard.
- **C2:** Holding perfume vapor on a shelf, the gold canister is glass and the green canister is cardboard.
- **T1:** The gold canister leaks perfume vapor.
- **T2:** The green canister leaks perfume vapor.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting glass vs cardboard canisters; parent for `PF11h`.

### PF11e (`trapping_odors_and_vapors` | `foil_vs_paper_towel_aroma` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=PF11a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora wraps a pot of spiced stew closely in aluminum foil.
- **C2:** Nora wraps a pot of spiced stew closely in paper towel.
- **T1:** Cooking aroma stays inside the pot.
- **T2:** Cooking aroma escapes from the pot.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `PF11a` holding targets fixed.

### PF11f (`trapping_odors_and_vapors` | `plastic_wrap_vs_tissue_mint` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=PF11b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ava folds a minty soap bar snug inside plastic wrap.
- **C2:** Ava folds a minty soap bar snug inside tissue paper.
- **T1:** Mint scent does not leak out.
- **T2:** The wrap does not trap scent.
- **Notes:** 10w / 10w; 6w / 6w. Matched negated-target twin of `PF11b` with zero negation in contexts.

### PF11g (`trapping_odors_and_vapors` | `silicone_vs_coffee_filter_vapor` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=PF11c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Ben pressed a silicone lid snugly onto a steaming camp mug.
- **C2:** Ben pressed a coffee filter snugly onto a steaming camp mug.
- **T1:** Water vapor collected under the top.
- **T2:** Water vapor rose through the top.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense twin of `PF11c`.

### PF11h (`trapping_odors_and_vapors` | `canisters_glass_vs_cardboard_perfume_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=PF11d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Holding perfume vapor on a shelf, the green canister is glass and the gold canister is cardboard.
- **C2:** Holding perfume vapor on a shelf, the gold canister is glass and the green canister is cardboard.
- **T1:** The green canister traps perfume vapor.
- **T2:** The gold canister traps perfume vapor.
- **Notes:** 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF11d` querying the glass canister on identical contexts.

---

### Sub-scenario 3.4: `reverse_airtight_or_breathable` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Observing whether a pouch holds blown air, whether a wrap traps cooking aroma or perfume vapor, or whether a curtain stops smoke reveals either the hidden barrier material or whether it is airtight vs breathable.*

### PF12a (`reverse_airtight_or_breathable` | `pouch_rubber_vs_cotton_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Blown full of breath and pinched shut, a pouch stays plump with air.
- **C2:** Blown full of breath and pinched shut, a pouch loses air through its sides.
- **T1:** The pouch consists of rubber.
- **T2:** The pouch consists of cotton cloth.
- **Notes:** 13w / 14w; 5w / 6w. Reverse material diagnosis from air retention vs leakage; parent for `PF12f`.

### PF12b (`reverse_airtight_or_breathable` | `lunchbox_foil_vs_towel_aroma_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tucked snug over a lunchbox of spiced stew, a sheet locks the cooking aroma inside.
- **C2:** Tucked snug over a lunchbox of spiced stew, a sheet lets the cooking aroma escape.
- **T1:** The sheet uses aluminum foil.
- **T2:** The sheet uses paper towel.
- **Notes:** 15w / 15w; 5w / 5w. Reverse wrap diagnosis from cooking aroma containment; parent for past-tense `PF12g`.

### PF12c (`reverse_airtight_or_breathable` | `jar_perfume_vapor_cover_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Fastened over a jar of perfume vapor, a cover keeps the scent locked in.
- **C2:** Fastened over a jar of perfume vapor, a cover lets the scent drift out.
- **T1:** The cover is airtight.
- **T2:** The cover is breathable.
- **Notes:** 14w / 14w; 4w / 4w. Anonymous-substance reverse diagnostic on vapor-trapping vs breathable jar cover.

### PF12d (`reverse_airtight_or_breathable` | `curtains_smoke_airflow_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=nature`)
- **C1:** Downwind of campfire smoke, the brown curtain blocks every wisp while the gray curtain lets smoke pass.
- **C2:** Downwind of campfire smoke, the gray curtain blocks every wisp while the brown curtain lets smoke pass.
- **T1:** The brown curtain stops airflow.
- **T2:** The gray curtain stops airflow.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `PF12e`.

### PF12e (`reverse_airtight_or_breathable` | `curtains_smoke_airflow_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=PF12d` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=nature`)
- **C1:** Downwind of campfire smoke, the gray curtain lets smoke pass while the brown curtain blocks every wisp.
- **C2:** Downwind of campfire smoke, the brown curtain lets smoke pass while the gray curtain blocks every wisp.
- **T1:** The brown curtain stops airflow.
- **T2:** The gray curtain stops airflow.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `PF12d`, preserving every word while naming the breathable curtain first.

### PF12f (`reverse_airtight_or_breathable` | `pouch_rubber_vs_cotton_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=PF12a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Blown full of breath and pinched shut, a pouch stays plump with air.
- **C2:** Blown full of breath and pinched shut, a pouch loses air through its sides.
- **T1:** Rubber forms the pouch.
- **T2:** Cotton cloth forms the pouch.
- **Notes:** 13w / 14w; 4w / 5w. Matched target-synonym twin of `PF12a` holding contexts fixed.

### PF12g (`reverse_airtight_or_breathable` | `lunchbox_foil_vs_towel_aroma_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=PF12b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tucked snug over a lunchbox of spiced stew, a sheet locked the cooking aroma inside.
- **C2:** Tucked snug over a lunchbox of spiced stew, a sheet let the cooking aroma escape.
- **T1:** The sheet used aluminum foil.
- **T2:** The sheet used paper towel.
- **Notes:** 15w / 15w; 5w / 5w. Matched past-tense twin of `PF12b`.

---

## Skill 4: `permeability_and_containment_dissociation` (`PF13a–PF16h`, 4 sub-scenarios, 31 pairs, 2 grids)

*Plain definition: Decouples permeability and containment from misleading surface cues—rigidity/heaviness vs. waterproofness, thick flexible layers vs. thin non-porous films, holding fine dry solids vs. blocking liquids/gases, and visual opacity vs. barrier sealing—with two strict 2×2 `cue_alignment × mention_order` grids (`PF13`, `PF16`).*

### Sub-scenario 4.1: `rigid_and_heavy_vs_waterproof` (8 pairs: 4 core + 4 ctrl; Grid `PF13`)
*Plain goal: Decouples thickness, rigidity, and weight from waterproofness—heavy porous solids (`unglazed clay`, `brick`, `sandstone`) absorb water, whereas thin flexible non-porous films (`aluminum foil`, `rubber`) keep water out.*

### PF13a (`rigid_and_heavy_vs_waterproof` | `tray_absorb_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=PF13b` | `grid=PF13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Filled with water, the red tray is thin cardboard and the blue tray is thick glass.
- **C2:** Filled with water, the blue tray is thin cardboard and the red tray is thick glass.
- **T1:** The red tray absorbs water.
- **T2:** The blue tray absorbs water.
- **Notes:** 16w / 16w; 5w / 5w. Grid `PF13` aligned cell (`thin` aligns with absorbing, `thick` with blocking), correct entity first; parent for `PF13e`.

### PF13b (`rigid_and_heavy_vs_waterproof` | `tray_absorb_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=PF13a` | `grid=PF13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Filled with water, the red tray is thick unglazed clay and the blue tray is thin aluminum foil.
- **C2:** Filled with water, the blue tray is thick unglazed clay and the red tray is thin aluminum foil.
- **T1:** The red tray absorbs water.
- **T2:** The blue tray absorbs water.
- **Notes:** 18w / 18w; 5w / 5w. Grid `PF13` conflicting cell (`thick` conflicts with absorbing, `thin` with blocking), correct entity first; parent for `PF13f`.

### PF13c (`rigid_and_heavy_vs_waterproof` | `heavy_brick_vs_thin_foil_rain` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Rain hits a heavy brick sitting on a porch step.
- **C2:** Rain hits thin aluminum foil sitting on a porch step.
- **T1:** Moisture soaks into the surface.
- **T2:** Moisture stays on the surface.
- **Notes:** 10w / 10w; 5w / 5w. Single-entity conflicting dissociation contrasting heavy porous brick vs thin aluminum foil; parent for passive `PF13g`.

### PF13d (`rigid_and_heavy_vs_waterproof` | `sandstone_vs_thin_rubber_coaster` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sam drips water onto a hard sandstone coaster.
- **C2:** Sam drips water onto a thin rubber coaster.
- **T1:** Water sinks into the coaster.
- **T2:** Water pools on the coaster.
- **Notes:** 8w / 8w; 5w / 5w. Single-entity conflicting dissociation contrasting hard porous sandstone vs thin rubber; parent for `PF13h`.

### PF13e (`rigid_and_heavy_vs_waterproof` | `tray_absorb_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=PF13a` | `grid=PF13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Filled with water, the blue tray is thick glass and the red tray is thin cardboard.
- **C2:** Filled with water, the red tray is thick glass and the blue tray is thin cardboard.
- **T1:** The red tray absorbs water.
- **T2:** The blue tray absorbs water.
- **Notes:** 16w / 16w; 5w / 5w. Grid `PF13` aligned mention-order twin of `PF13a`, preserving every word while naming thin cardboard second.

### PF13f (`rigid_and_heavy_vs_waterproof` | `tray_absorb_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=PF13b` | `grid=PF13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Filled with water, the blue tray is thin aluminum foil and the red tray is thick unglazed clay.
- **C2:** Filled with water, the red tray is thin aluminum foil and the blue tray is thick unglazed clay.
- **T1:** The red tray absorbs water.
- **T2:** The blue tray absorbs water.
- **Notes:** 18w / 18w; 5w / 5w. Grid `PF13` conflicting mention-order twin of `PF13b`, preserving every word while naming thick unglazed clay second.

### PF13g (`rigid_and_heavy_vs_waterproof` | `heavy_brick_vs_thin_foil_rain` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=PF13c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A heavy brick sitting on a porch step is hit by rain.
- **C2:** Thin aluminum foil sitting on a porch step is hit by rain.
- **T1:** Moisture soaks into the surface.
- **T2:** Moisture stays on the surface.
- **Notes:** 12w / 12w; 5w / 5w. Matched passive-voice twin of `PF13c` holding targets fixed.

### PF13h (`rigid_and_heavy_vs_waterproof` | `sandstone_vs_thin_rubber_coaster` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=PF13d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sam pours water over a hard sandstone coaster.
- **C2:** Sam pours water over a thin rubber coaster.
- **T1:** Water sinks into the coaster.
- **T2:** Water pools on the coaster.
- **Notes:** 8w / 8w; 5w / 5w. Matched synonym-predicate twin of `PF13d` holding targets fixed.

---

### Sub-scenario 4.2: `thick_soft_layers_vs_thin_film` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Decouples flexible material thickness from barrier sealing—thick porous pads and cloths (`thick felt`, `thick foam sponge`, `thick cotton cloth`, `thick burlap`) let water, breath, and aromas pass, whereas thin non-porous films (`thin plastic wrap`, `thin rubber`, `thin vinyl tarp`, `thin aluminum foil`) stop them.*

### PF14a (`thick_soft_layers_vs_thin_film` | `thick_felt_vs_thin_plastic_wrap_water` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya splashes water onto thick felt.
- **C2:** Maya splashes water onto thin plastic wrap.
- **T1:** Water soaks into the material.
- **T2:** Water stays on the surface.
- **Notes:** 6w / 7w; 5w / 5w. Direct single-entity thickness dissociation contrasting thick felt vs thin plastic wrap; parent for `PF14e`.

### PF14b (`thick_soft_layers_vs_thin_film` | `thick_sponge_vs_thin_rubber_breath` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Leo covers a tube end with a thick foam sponge and blows breath in.
- **C2:** Leo covers a tube end with thin rubber and blows breath in.
- **T1:** Breath passes through the end.
- **T2:** Breath stops at the end.
- **Notes:** 14w / 12w; 5w / 5w. Airflow thickness dissociation contrasting thick foam sponge vs thin rubber with zero context negation; parent for `PF14f`.

### PF14c (`thick_soft_layers_vs_thin_film` | `thick_cotton_vs_thin_tarp_bench` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Rain falls onto thick cotton cloth spread over a bench.
- **C2:** Rain falls onto thin vinyl tarp spread over a bench.
- **T1:** The bench gets wet underneath.
- **T2:** The bench remains dry underneath.
- **Notes:** 10w / 10w; 5w / 5w. Outdoor rain thickness dissociation contrasting thick cotton cloth vs thin vinyl tarp; parent for past-tense `PF14h`.

### PF14d (`thick_soft_layers_vs_thin_film` | `wraps_thick_burlap_vs_thin_foil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Over stew at a stall, the tan wrap is thick burlap and the gray wrap is thin aluminum foil.
- **C2:** Over stew at a stall, the gray wrap is thick burlap and the tan wrap is thin aluminum foil.
- **T1:** Cooking aroma escapes the tan wrap.
- **T2:** Cooking aroma escapes the gray wrap.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting thick burlap vs thin aluminum foil over stew; parent for `PF14g`.

### PF14e (`thick_soft_layers_vs_thin_film` | `thick_felt_vs_thin_plastic_wrap_water` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=PF14a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya splashes water onto thick felt.
- **C2:** Maya splashes water onto thin plastic wrap.
- **T1:** The material draws water in.
- **T2:** The surface holds water outside.
- **Notes:** 6w / 7w; 5w / 5w. Matched target-synonym twin of `PF14a` holding contexts fixed.

### PF14f (`thick_soft_layers_vs_thin_film` | `thick_sponge_vs_thin_rubber_breath` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=PF14b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Leo covers a tube end with a thick foam sponge and blows breath in.
- **C2:** Leo covers a tube end with thin rubber and blows breath in.
- **T1:** Breath does not stop inside.
- **T2:** Breath does not pass through.
- **Notes:** 14w / 12w; 5w / 5w. Matched negated-target twin of `PF14b` with zero negation in contexts.

### PF14g (`thick_soft_layers_vs_thin_film` | `wraps_thick_burlap_vs_thin_foil_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=PF14d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Over stew at a stall, the tan wrap is thick burlap and the gray wrap is thin aluminum foil.
- **C2:** Over stew at a stall, the gray wrap is thick burlap and the tan wrap is thin aluminum foil.
- **T1:** The gray wrap traps cooking aroma.
- **T2:** The tan wrap traps cooking aroma.
- **Notes:** 19w / 19w; 6w / 6w. Matched target-polarity converse of `PF14d` querying thin aluminum foil on identical contexts.

### PF14h (`thick_soft_layers_vs_thin_film` | `thick_cotton_vs_thin_tarp_bench` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=PF14c` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Rain fell onto thick cotton cloth spread over a bench.
- **C2:** Rain fell onto thin vinyl tarp spread over a bench.
- **T1:** The bench got wet underneath.
- **T2:** The bench remained dry underneath.
- **Notes:** 10w / 10w; 5w / 5w. Matched past-tense twin of `PF14c`.

---

### Sub-scenario 4.3: `holding_fine_solids_vs_blocking_fluids` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Overcomes the `"holds fine powder = sealed barrier"` shortcut—tight fabrics and filter papers (`cotton cloth`, `coffee filter`, `paper towel`, `canvas`) retain fine dry powders (`flour`, `table salt`, `cornstarch`, `baking soda`) yet still let liquids, oil, air, or steam pass through.*

### PF15a (`holding_fine_solids_vs_blocking_fluids` | `cotton_vs_rubber_flour_then_water` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A cotton cloth pouch holds flour inside, then Sam pours water in.
- **C2:** A rubber pouch holds flour inside, then Sam pours water in.
- **T1:** Water seeps through the pouch.
- **T2:** Water stays inside the pouch.
- **Notes:** 12w / 11w; 5w / 5w. Cross-phase dissociation contrasting flour-holding cotton cloth vs rubber poured with water; parent for `PF15e`.

### PF15b (`holding_fine_solids_vs_blocking_fluids` | `filter_vs_foil_salt_then_vapor` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A coffee filter holds table salt, then Maya stretches it over a steaming pot.
- **C2:** Aluminum foil holds table salt, then Maya stretches it over a steaming pot.
- **T1:** Water vapor passes through the top.
- **T2:** Water vapor collects under the top.
- **Notes:** 14w / 13w; 6w / 6w. Cross-phase dissociation contrasting salt-holding coffee filter vs aluminum foil over steam with zero context negation; parent for `PF15f`.

### PF15c (`holding_fine_solids_vs_blocking_fluids` | `towel_vs_wrap_cornstarch_then_oil` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Paper towel holds dry cornstarch, then Owen drips cooking oil onto it.
- **C2:** Plastic wrap holds dry cornstarch, then Owen drips cooking oil onto it.
- **T1:** Oil bleeds through underneath.
- **T2:** Oil pools on top.
- **Notes:** 12w / 12w; 4w / 4w. Cross-phase dissociation contrasting cornstarch-holding paper towel vs plastic wrap under cooking oil; parent for past-tense `PF15g`.

### PF15d (`holding_fine_solids_vs_blocking_fluids` | `bags_canvas_vs_silicone_soda_air_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** After holding baking soda, pumped with air, the green bag is canvas and the gold bag is silicone.
- **C2:** After holding baking soda, pumped with air, the gold bag is canvas and the green bag is silicone.
- **T1:** The gold bag holds its air.
- **T2:** The green bag holds its air.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting baking-soda-holding canvas vs silicone bags pumped with air.

### PF15e (`holding_fine_solids_vs_blocking_fluids` | `cotton_vs_rubber_flour_then_water` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=PF15a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A cotton cloth pouch keeps flour inside, then Sam tips water in.
- **C2:** A rubber pouch keeps flour inside, then Sam tips water in.
- **T1:** Water seeps through the pouch.
- **T2:** Water stays inside the pouch.
- **Notes:** 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `PF15a` holding targets fixed.

### PF15f (`holding_fine_solids_vs_blocking_fluids` | `filter_vs_foil_salt_then_vapor` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=PF15b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A coffee filter holds table salt, then Maya stretches it over a steaming pot.
- **C2:** Aluminum foil holds table salt, then Maya stretches it over a steaming pot.
- **T1:** The top does not trap vapor.
- **T2:** Vapor does not pass through.
- **Notes:** 14w / 13w; 6w / 5w. Matched negated-target twin of `PF15b` with zero negation in contexts.

### PF15g (`holding_fine_solids_vs_blocking_fluids` | `towel_vs_wrap_cornstarch_then_oil` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=PF15c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Paper towel held dry cornstarch, then Owen dripped cooking oil onto it.
- **C2:** Plastic wrap held dry cornstarch, then Owen dripped cooking oil onto it.
- **T1:** Oil bled through underneath.
- **T2:** Oil pooled on top.
- **Notes:** 12w / 12w; 4w / 4w. Matched past-tense twin of `PF15c`.

---

### Sub-scenario 4.4: `opacity_cue_vs_permeability` (8 pairs: 4 core + 4 ctrl; Grid `PF16`)
*Plain goal: Decouples visual opacity from barrier permeability—transparent non-porous barriers (`clear plastic wrap`, `clear glass`) block smoke, vapor, and rain completely, whereas dark opaque porous materials (`dark burlap`, `brown cardboard`, `dark felt`) let them pass through.*

### PF16a (`opacity_cue_vs_permeability` | `flap_smoke_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=PF16b` | `grid=PF16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Facing campfire smoke, the red flap is dark rubber and the blue flap is sheer cheesecloth.
- **C2:** Facing campfire smoke, the blue flap is dark rubber and the red flap is sheer cheesecloth.
- **T1:** Smoke stays behind the red flap.
- **T2:** Smoke stays behind the blue flap.
- **Notes:** 16w / 16w; 6w / 6w. Grid `PF16` aligned cell (`dark` aligns with blocking, `sheer` with passing), correct entity first; parent for `PF16e`.

### PF16b (`opacity_cue_vs_permeability` | `flap_smoke_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=PF16a` | `grid=PF16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Facing campfire smoke, the red flap is clear plastic wrap and the blue flap is dark burlap.
- **C2:** Facing campfire smoke, the blue flap is clear plastic wrap and the red flap is dark burlap.
- **T1:** Smoke stays behind the red flap.
- **T2:** Smoke stays behind the blue flap.
- **Notes:** 17w / 17w; 6w / 6w. Grid `PF16` conflicting cell (`clear` conflicts with blocking, `dark` with passing), correct entity first; parent for `PF16f`.

### PF16c (`opacity_cue_vs_permeability` | `clear_wrap_vs_cardboard_perfume` | `material_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora tapes clear plastic wrap over a jar of perfume vapor.
- **C2:** Nora tapes brown cardboard over a jar of perfume vapor.
- **T1:** Perfume vapor remains inside the jar.
- **T2:** Perfume vapor escapes from the jar.
- **Notes:** 11w / 10w; 6w / 6w. Single-entity conflicting dissociation contrasting clear plastic wrap vs opaque brown cardboard; parent for `PF16g`.

### PF16d (`opacity_cue_vs_permeability` | `roofs_clear_glass_vs_dark_felt_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Under heavy rain at a stop, the green roof is clear glass and the gold roof is dark felt.
- **C2:** Under heavy rain at a stop, the gold roof is clear glass and the green roof is dark felt.
- **T1:** Rain drips through the gold roof.
- **T2:** Rain drips through the green roof.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting clear glass vs dark felt transit roofs; parent for `PF16h`.

### PF16e (`opacity_cue_vs_permeability` | `flap_smoke_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=PF16a` | `grid=PF16` | `row_factor=aligned` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Facing campfire smoke, the blue flap is sheer cheesecloth and the red flap is dark rubber.
- **C2:** Facing campfire smoke, the red flap is sheer cheesecloth and the blue flap is dark rubber.
- **T1:** Smoke stays behind the red flap.
- **T2:** Smoke stays behind the blue flap.
- **Notes:** 16w / 16w; 6w / 6w. Grid `PF16` aligned mention-order twin of `PF16a`, preserving every word while naming dark rubber second.

### PF16f (`opacity_cue_vs_permeability` | `flap_smoke_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=PF16b` | `grid=PF16` | `row_factor=conflicting` | `column_factor=correct_second` | `supplement=dissociation` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Facing campfire smoke, the blue flap is dark burlap and the red flap is clear plastic wrap.
- **C2:** Facing campfire smoke, the red flap is dark burlap and the blue flap is clear plastic wrap.
- **T1:** Smoke stays behind the red flap.
- **T2:** Smoke stays behind the blue flap.
- **Notes:** 17w / 17w; 6w / 6w. Grid `PF16` conflicting mention-order twin of `PF16b`, preserving every word while naming clear plastic wrap second.

### PF16g (`opacity_cue_vs_permeability` | `clear_wrap_vs_cardboard_perfume` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=PF16c` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora tapes clear plastic wrap over a jar of perfume vapor.
- **C2:** Nora tapes brown cardboard over a jar of perfume vapor.
- **T1:** The cover locks the scent in.
- **T2:** The cover lets the scent out.
- **Notes:** 11w / 10w; 6w / 6w. Matched target-synonym twin of `PF16c` holding contexts fixed.

### PF16h (`opacity_cue_vs_permeability` | `roofs_clear_glass_vs_dark_felt_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=PF16d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Under heavy rain at a stop, the green roof is clear glass and the gold roof is dark felt.
- **C2:** Under heavy rain at a stop, the gold roof is clear glass and the green roof is dark felt.
- **T1:** The green roof sheds the rain.
- **T2:** The gold roof sheds the rain.
- **Notes:** 19w / 19w; 6w / 6w. Matched target-polarity converse of `PF16d` querying the clear glass roof on identical contexts.
