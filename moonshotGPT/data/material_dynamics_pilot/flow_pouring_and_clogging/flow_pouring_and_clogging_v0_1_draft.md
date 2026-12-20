# Flow, pouring, and clogging family draft — v0.1 (158 pairs: 104 core + 54 matched controls; 2 grids)

Design draft for `flow_pouring_and_clogging`, Family 1 of 5 planned families in `material_dynamics_pilot` (`flow_pouring_and_clogging`, `mixing_dissolving_and_settling`, `thermal_conduction_and_heat_response`, `drying_curing_and_environmental_aging`, `combustion_charring_and_fire_resistance`).

- **Weighting:** `domain (material_dynamics) -> family (flow_pouring_and_clogging) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **liquid viscosity and pouring/dripping/spreading flow rate, temperature thinning and clinging flow, granular pouring, clumping, and spout jamming, and flow/clogging cue dissociations** across everyday materials from [substances.py](../../material_properties_pilot/substances.py).
- **Explicit boundary exclusions:**
  - **No external solid objects moved or dragged through stationary vats** → covered in `physical_dynamics_pilot/fluid_drag_and_lift` (`FD06`). Every scene here tests how the **fluid or granular material itself** pours, drips, spreads, thins, or jams.
  - **No static final granular mounds vs. horizontal liquid leveling** → covered in `material_properties_pilot/states_of_matter_and_compressibility` (`SM13–SM17`).
  - **No mixture sieving or mesh filtration** → covered in `material_properties_pilot/permeability_filtration_and_containment` (`PF05–PF08`).
  - **No viscosity-adjective leakage in forward contexts** — never label a liquid `"runny"`, `"thin"`, `"thick"`, `"viscous"`, or `"sticky"` in forward contexts when flow speed is what is being tested.
- **Scene minimalism & length caps:** Default to **1 material/object + 1 tool/environment** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"` or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `liquid_viscosity_and_flow_rate` | `pouring_from_tilted_vessels`, `dripping_and_draining_through_openings`, `spreading_across_surfaces_and_slopes`, `reverse_viscosity_from_flow_speed` | Drafted | `FP01a–FP04i` | 37 (24 core + 13 ctrl) |
| `temperature_thinning_and_clinging_flow` | `warm_vs_chilled_syrup_and_honey`, `warm_vs_cold_oil_and_thick_fluids`, `wall_clinging_and_draining_coatings`, `reverse_temperature_or_coating_diagnosis` | Drafted | `FP05a–FP08i` | 37 (24 core + 13 ctrl) |
| `granular_pouring_clumping_and_jamming` | `coarse_bridging_vs_fine_pouring`, `damp_clumping_vs_dry_free_flow`, `breaking_jams_by_tapping_and_shaking`, `reverse_granular_flow_and_jam_diagnosis` | Drafted | `FP09a–FP12i` | 37 (24 core + 13 ctrl) |
| `flow_and_clogging_dissociation` | `dark_or_cloudy_vs_flow_speed`, `smooth_or_slick_cue_vs_flow_and_jamming`, `fine_damp_clumping_vs_dry_pouring`, `vessel_size_vs_viscosity_and_warming` | Drafted | `FP13a–FP16l` | 47 (32 core + 15 ctrl; 2 grids) |
| **Total** | **16 sub-scenarios drafted** | **Drafted** | **`FP01a–FP16l`** | **158 (104 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (52 base + 2 grid-supplement = 54 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (8 base + 2 grid supplement):** `FP01f↔FP01g`, `FP04f↔FP04g`, `FP05f↔FP05g`, `FP08f↔FP08g`, `FP09f↔FP09g`, `FP12f↔FP12g`, `FP13a↔FP13i`, `FP13b↔FP13j`, `FP16a↔FP16i` *(supplement)*, `FP16b↔FP16j` *(supplement)*
- **`context_voice=passive` (4):** `FP01a↔FP01h`, `FP05a↔FP05h`, `FP09a↔FP09h`, `FP13c↔FP13k`
- **`synonym_predicate` (8):** `FP02a↔FP02g`, `FP03a↔FP03g`, `FP06a↔FP06g`, `FP07a↔FP07g`, `FP10a↔FP10g`, `FP11a↔FP11g`, `FP13d↔FP13l`, `FP15a↔FP15i`
- **`target_synonym` (8):** `FP01b↔FP01i`, `FP04a↔FP04h`, `FP05b↔FP05i`, `FP08a↔FP08h`, `FP09b↔FP09i`, `FP12a↔FP12h`, `FP14a↔FP14i`, `FP16c↔FP16k`
- **`target_form=negated` (8, zero context negation):** `FP02b↔FP02h`, `FP03b↔FP03h`, `FP06b↔FP06h`, `FP07b↔FP07h`, `FP10b↔FP10h`, `FP11b↔FP11h`, `FP14b↔FP14j`, `FP15b↔FP15j`
- **`target_polarity=converse` (8):** `FP02f↔FP02i`, `FP03f↔FP03j`, `FP06f↔FP06i`, `FP07f↔FP07j`, `FP10f↔FP10i`, `FP11f↔FP11j`, `FP14h↔FP14k`, `FP16h↔FP16l`
- **`tense=past` (8):** `FP03c↔FP03i`, `FP04b↔FP04i`, `FP07c↔FP07i`, `FP08b↔FP08i`, `FP11c↔FP11i`, `FP12b↔FP12i`, `FP14c↔FP14l`, `FP15c↔FP15k`
- **Strict 2×2 dissociation grids (2):** `FP13` (`FP13a/b/i/j`, `cue_alignment × mention_order`), `FP16` (`FP16a/b/i/j`, `cue_alignment × mention_order`)

---

## Skill 1: `liquid_viscosity_and_flow_rate` (`FP01a–FP04i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests how liquid viscosity governs self-flow—whether thin runny liquids (`water`, `vinegar`, `apple juice`, `rubbing alcohol`, `clear broth`, `iced tea`, `cranberry juice`, `orange juice`, `milk`, `black coffee`, `chocolate milk`) pour briskly, drip cleanly, drain quickly, and spread wide across trays and slopes, whereas thick viscous liquids (`honey`, `molasses`, `corn syrup`, `maple syrup`, `motor oil`, `cooking oil`, `wet paint`) pour slowly, hang in thick strands, drain sluggishly, and mound before spreading, plus reverse diagnosis from observed flow speed.*

### Sub-scenario 1.1: `pouring_from_tilted_vessels` (9 pairs: 6 core + 3 ctrl)
*Plain goal: When tilted sideways, thin liquids gush briskly out of pitchers, cans, mugs, tins, jugs, and jars, whereas viscous liquids creep or ooze out slowly.*

### FP01a (`pouring_from_tilted_vessels` | `pitcher_vinegar_vs_molasses` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya tips a pitcher of vinegar sideways.
- **C2:** Maya tips a pitcher of molasses sideways.
- **T1:** The stream gushes out briskly.
- **T2:** The stream creeps out slowly.
- **Notes:** 7w / 7w; 5w / 5w. Household pitcher pour contrasting vinegar vs molasses; parent for passive `FP01h`.

### FP01b (`pouring_from_tilted_vessels` | `can_alcohol_vs_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic tilts a can of rubbing alcohol downward.
- **C2:** A mechanic tilts a can of motor oil downward.
- **T1:** The liquid rushes past the lip.
- **T2:** The liquid drags past the lip.
- **Notes:** 9w / 9w; 6w / 6w. Workshop pour contrasting rubbing alcohol vs motor oil; parent for `FP01i`.

### FP01c (`pouring_from_tilted_vessels` | `mug_apple_juice_vs_honey` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Sam leans a mug of apple juice over.
- **C2:** At camp, Sam leans a mug of honey over.
- **T1:** The pour surges out fast.
- **T2:** The pour oozes out slowly.
- **Notes:** 10w / 9w; 5w / 5w. Camp mug pour contrasting apple juice vs honey.

### FP01d (`pouring_from_tilted_vessels` | `tin_water_vs_wet_paint` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Near a curb, a painter upends a tin of water.
- **C2:** Near a curb, a painter upends a tin of wet paint.
- **T1:** The contents splash out rapidly.
- **T2:** The contents slump out sluggishly.
- **Notes:** 10w / 11w; 5w / 5w. Curbside paint-tin contrast between water vs wet paint.

### FP01e (`pouring_from_tilted_vessels` | `jug_iced_tea_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Beside the bleachers, Nora angles a jug of iced tea.
- **C2:** Beside the bleachers, Nora angles a jug of corn syrup.
- **T1:** The mouth clears right away.
- **T2:** The mouth trickles for minutes.
- **Notes:** 10w / 10w; 5w / 5w. Bleacher jug contrast between iced tea vs corn syrup.

### FP01f (`pouring_from_tilted_vessels` | `jars_milk_vs_maple_syrup_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tipped sideways, the left jar pours milk and the right jar pours maple syrup.
- **C2:** Tipped sideways, the right jar pours milk and the left jar pours maple syrup.
- **T1:** The left jar empties first.
- **T2:** The right jar empties first.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting milk vs maple syrup; parent for `FP01g`.

### FP01g (`pouring_from_tilted_vessels` | `jars_milk_vs_maple_syrup_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FP01f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tipped sideways, the right jar pours maple syrup and the left jar pours milk.
- **C2:** Tipped sideways, the left jar pours maple syrup and the right jar pours milk.
- **T1:** The left jar empties first.
- **T2:** The right jar empties first.
- **Notes:** 14w / 14w; 5w / 5w. Strict mention-order twin of `FP01f`, preserving every word while naming maple syrup first.

### FP01h (`pouring_from_tilted_vessels` | `pitcher_vinegar_vs_molasses` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FP01a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A pitcher of vinegar is tipped sideways by Maya.
- **C2:** A pitcher of molasses is tipped sideways by Maya.
- **T1:** The stream gushes out briskly.
- **T2:** The stream creeps out slowly.
- **Notes:** 9w / 9w; 5w / 5w. Matched passive-voice twin of `FP01a` holding targets fixed.

### FP01i (`pouring_from_tilted_vessels` | `can_alcohol_vs_motor_oil` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FP01b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic tilts a can of rubbing alcohol downward.
- **C2:** A mechanic tilts a can of motor oil downward.
- **T1:** The liquid shoots past the lip.
- **T2:** The liquid crawls past the lip.
- **Notes:** 9w / 9w; 6w / 6w. Matched target-synonym twin of `FP01b` holding contexts fixed.

---

### Sub-scenario 1.2: `dripping_and_draining_through_openings` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Thin liquids drain briskly through funnels, spouts, and taps and shed quick drops off lifted tools, whereas viscous liquids back up in openings and hang in clinging strands.*

### FP02a (`dripping_and_draining_through_openings` | `funnel_broth_vs_honey` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen pours clear broth into a narrow kitchen funnel.
- **C2:** Owen pours honey into a narrow kitchen funnel.
- **T1:** The funnel drains rapidly.
- **T2:** The funnel backs up.
- **Notes:** 9w / 8w; 4w / 4w. Kitchen funnel draining contrast between clear broth vs honey; parent for `FP02g`.

### FP02b (`dripping_and_draining_through_openings` | `dipstick_water_vs_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker lifts a dipstick out of water.
- **C2:** A worker lifts a dipstick out of motor oil.
- **T1:** The dipstick sheds drops rapidly.
- **T2:** The dipstick holds clinging beads.
- **Notes:** 8w / 9w; 5w / 5w. Workshop dipstick dripping contrast between water vs motor oil; zero context negation, parent for `FP02h`.

### FP02c (`dripping_and_draining_through_openings` | `spout_cranberry_vs_maple_syrup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a trail, Eli opens a spout holding cranberry juice.
- **C2:** On a trail, Eli opens a spout holding maple syrup.
- **T1:** The spout shoots a lively jet.
- **T2:** The spout trails a heavy ribbon.
- **Notes:** 10w / 10w; 6w / 6w. Trail canteen spout contrast between cranberry juice vs maple syrup.

### FP02d (`dripping_and_draining_through_openings` | `tap_vinegar_vs_molasses` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a repair bay, a tap releases vinegar from a tank.
- **C2:** At a repair bay, a tap releases molasses from a tank.
- **T1:** The outlet spurts freely.
- **T2:** The outlet drips sluggishly.
- **Notes:** 11w / 11w; 4w / 4w. Repair-bay tap contrast between vinegar vs molasses.

### FP02e (`dripping_and_draining_through_openings` | `ladle_orange_juice_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a field cooler, Dana raises a ladle from orange juice.
- **C2:** By a field cooler, Dana raises a ladle from corn syrup.
- **T1:** The rim clears within seconds.
- **T2:** The rim leaves sticky threads.
- **Notes:** 11w / 11w; 5w / 5w. Field-cooler ladle dripping contrast between orange juice vs corn syrup.

### FP02f (`dripping_and_draining_through_openings` | `funnels_apple_juice_vs_paint_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In matched funnels, the left holds apple juice and the right holds wet paint.
- **C2:** In matched funnels, the right holds apple juice and the left holds wet paint.
- **T1:** The left spout finishes first.
- **T2:** The right spout finishes first.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting apple juice vs wet paint; parent for converse `FP02i`.

### FP02g (`dripping_and_draining_through_openings` | `funnel_broth_vs_honey` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FP02a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen ladles clear broth into a narrow kitchen funnel.
- **C2:** Owen ladles honey into a narrow kitchen funnel.
- **T1:** The funnel drains rapidly.
- **T2:** The funnel backs up.
- **Notes:** 9w / 8w; 4w / 4w. Matched synonym-predicate twin of `FP02a` replacing `pours` with `ladles`.

### FP02h (`dripping_and_draining_through_openings` | `dipstick_water_vs_motor_oil` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FP02b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker lifts a dipstick out of water.
- **C2:** A worker lifts a dipstick out of motor oil.
- **T1:** The drops do not hang long.
- **T2:** The drops do not fall fast.
- **Notes:** 8w / 9w; 6w / 6w. Matched negated-target twin of `FP02b` with zero negation words in either context.

### FP02i (`dripping_and_draining_through_openings` | `funnels_apple_juice_vs_paint_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FP02f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In matched funnels, the left holds apple juice and the right holds wet paint.
- **C2:** In matched funnels, the right holds apple juice and the left holds wet paint.
- **T1:** The right spout lags behind.
- **T2:** The left spout lags behind.
- **Notes:** 14w / 14w; 5w / 5w. Matched converse-polarity twin of `FP02f` querying which spout finishes slower.

---

### Sub-scenario 1.3: `spreading_across_surfaces_and_slopes` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Runny liquid spills spread rapidly across flat counters and race down tilted boards, whereas viscous liquid puddles bunch up before spreading and crawl slowly down slopes.*

### FP03a (`spreading_across_surfaces_and_slopes` | `counter_water_vs_honey` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Toby drops a spoonful of water onto a flat counter.
- **C2:** Toby drops a spoonful of honey onto a flat counter.
- **T1:** The puddle fans out wide.
- **T2:** The puddle bunches up high.
- **Notes:** 10w / 10w; 5w / 5w. Household counter spreading contrast between water vs honey; parent for `FP03g`.

### FP03b (`spreading_across_surfaces_and_slopes` | `stone_vinegar_vs_molasses` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a slanted stone, Mila splashes vinegar near the top.
- **C2:** On a slanted stone, Mila splashes molasses near the top.
- **T1:** The streak races down the slope.
- **T2:** The streak crawls down the slope.
- **Notes:** 10w / 10w; 6w / 6w. Slanted stone runoff contrast between vinegar vs molasses; zero context negation, parent for `FP03h`.

### FP03c (`spreading_across_surfaces_and_slopes` | `bench_alcohol_vs_wet_paint` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Across a level workbench, a splash of rubbing alcohol lands.
- **C2:** Across a level workbench, a splash of wet paint lands.
- **T1:** The spill flattens outward rapidly.
- **T2:** The spill mounds upward thickly.
- **Notes:** 10w / 10w; 5w / 5w. Level workbench spreading contrast between rubbing alcohol vs wet paint; parent for past-tense `FP03i`.

### FP03d (`spreading_across_surfaces_and_slopes` | `curb_ramp_coffee_vs_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Down a curb ramp, black coffee spills from a cup.
- **C2:** Down a curb ramp, motor oil spills from a cup.
- **T1:** The runoff streaks toward the gutter.
- **T2:** The runoff inches along the ramp.
- **Notes:** 10w / 10w; 6w / 6w. Curb-ramp flow contrast between black coffee vs motor oil.

### FP03e (`spreading_across_surfaces_and_slopes` | `bench_choc_milk_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** On a sloped bench, chocolate milk lands near the crest.
- **C2:** On a sloped bench, corn syrup lands near the crest.
- **T1:** The drop speeds toward the edge.
- **T2:** The drop lags near the crest.
- **Notes:** 10w / 10w; 6w / 6w. Sloped-bench contrast between chocolate milk vs corn syrup.

### FP03f (`spreading_across_surfaces_and_slopes` | `plank_milk_vs_cooking_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a tilted plank, the left blot is milk and the right blot is cooking oil.
- **C2:** On a tilted plank, the right blot is milk and the left blot is cooking oil.
- **T1:** The left blot reaches bottom first.
- **T2:** The right blot reaches bottom first.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting milk vs cooking oil down a plank; parent for `FP03j`.

### FP03g (`spreading_across_surfaces_and_slopes` | `counter_water_vs_honey` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FP03a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Toby spills a spoonful of water onto a flat counter.
- **C2:** Toby spills a spoonful of honey onto a flat counter.
- **T1:** The puddle fans out wide.
- **T2:** The puddle bunches up high.
- **Notes:** 10w / 10w; 5w / 5w. Matched synonym-predicate twin of `FP03a` replacing `drops` with `spills`.

### FP03h (`spreading_across_surfaces_and_slopes` | `stone_vinegar_vs_molasses` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FP03b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a slanted stone, Mila splashes vinegar near the top.
- **C2:** On a slanted stone, Mila splashes molasses near the top.
- **T1:** The streak does not crawl slowly.
- **T2:** The streak does not race downward.
- **Notes:** 10w / 10w; 6w / 6w. Matched negated-target twin of `FP03b` with zero negation words in either context.

### FP03i (`spreading_across_surfaces_and_slopes` | `bench_alcohol_vs_wet_paint` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FP03c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Across a level workbench, a splash of rubbing alcohol landed.
- **C2:** Across a level workbench, a splash of wet paint landed.
- **T1:** The spill flattened outward rapidly.
- **T2:** The spill mounded upward thickly.
- **Notes:** 10w / 10w; 5w / 5w. Matched past-tense twin of `FP03c`.

### FP03j (`spreading_across_surfaces_and_slopes` | `plank_milk_vs_cooking_oil_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FP03f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a tilted plank, the left blot is milk and the right blot is cooking oil.
- **C2:** On a tilted plank, the right blot is milk and the left blot is cooking oil.
- **T1:** The right blot trails behind.
- **T2:** The left blot trails behind.
- **Notes:** 16w / 16w; 5w / 5w. Matched converse-polarity twin of `FP03f` querying the slower liquid.

---

### Sub-scenario 1.4: `reverse_viscosity_from_flow_speed` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a liquid gushes or inches out, darts or oozes down a slope, sheds quick drops or stretches strands, drains briskly or trickles, or fans wide vs. mounds tall diagnoses either its qualitative consistency (`runny`/`thick`, `low`/`high viscosity`) or the hidden liquid (`water` vs `motor oil`, `apple juice` vs `honey`, `vinegar` vs `molasses`, `iced tea`).*

### FP04a (`reverse_viscosity_from_flow_speed` | `jar_pour_runny_vs_thick_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=household`)
- **C1:** A clear liquid in the jar gushes out immediately.
- **C2:** A clear liquid in the jar inches out sluggishly.
- **T1:** The jar holds a runny liquid.
- **T2:** The jar holds a thick liquid.
- **Notes:** 9w / 9w; 6w / 6w. Direct anonymous-liquid reverse diagnosis from pour speed; parent for `FP04h`.

### FP04b (`reverse_viscosity_from_flow_speed` | `curb_slope_water_vs_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** On a sloped curb, a spilled liquid darts downward fast.
- **C2:** On a sloped curb, a spilled liquid oozes downward slowly.
- **T1:** The puddle consists of water.
- **T2:** The puddle consists of motor oil.
- **Notes:** 10w / 10w; 5w / 6w. Reverse substance diagnosis from curb-slope flow speed; parent for past-tense `FP04i`.

### FP04c (`reverse_viscosity_from_flow_speed` | `spoon_drips_juice_vs_honey_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** From a lifted spoon, the liquid sheds quick light drops.
- **C2:** From a lifted spoon, the liquid stretches long slow strands.
- **T1:** The spoon carries apple juice.
- **T2:** The spoon carries honey.
- **Notes:** 10w / 10w; 5w / 4w. Reverse substance diagnosis from dripping vs strand stretching.

### FP04d (`reverse_viscosity_from_flow_speed` | `funnel_drain_viscosity_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Inside a narrow funnel, the liquid drains through briskly.
- **C2:** Inside a narrow funnel, the liquid trickles through slowly.
- **T1:** The fluid shows low viscosity.
- **T2:** The fluid shows high viscosity.
- **Notes:** 9w / 9w; 5w / 5w. Reverse viscosity-property diagnosis from funnel drain rate.

### FP04e (`reverse_viscosity_from_flow_speed` | `bench_spread_vinegar_vs_molasses_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Dropped onto a flat bench, the liquid fans out wide.
- **C2:** Dropped onto a flat bench, the liquid mounds up tall.
- **T1:** The splash comes from vinegar.
- **T2:** The splash comes from molasses.
- **Notes:** 10w / 10w; 5w / 5w. Reverse substance diagnosis from flat spreading vs mounding.

### FP04f (`reverse_viscosity_from_flow_speed` | `jugs_iced_tea_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tipped equally, the left jug pours briskly and the right jug oozes slowly.
- **C2:** Tipped equally, the right jug pours briskly and the left jug oozes slowly.
- **T1:** The left jug stores iced tea.
- **T2:** The right jug stores iced tea.
- **Notes:** 13w / 13w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which jug holds thin iced tea; parent for `FP04g`.

### FP04g (`reverse_viscosity_from_flow_speed` | `jugs_iced_tea_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=FP04f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tipped equally, the right jug oozes slowly and the left jug pours briskly.
- **C2:** Tipped equally, the left jug oozes slowly and the right jug pours briskly.
- **T1:** The left jug stores iced tea.
- **T2:** The right jug stores iced tea.
- **Notes:** 13w / 13w; 6w / 6w. Strict mention-order twin of `FP04f`, preserving every word while naming the slow jug first.

### FP04h (`reverse_viscosity_from_flow_speed` | `jar_pour_runny_vs_thick_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FP04a` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=household`)
- **C1:** A clear liquid in the jar gushes out immediately.
- **C2:** A clear liquid in the jar inches out sluggishly.
- **T1:** The jar contains a watery fluid.
- **T2:** The jar contains a syrupy fluid.
- **Notes:** 9w / 9w; 6w / 6w. Matched target-synonym twin of `FP04a` holding contexts fixed.

### FP04i (`reverse_viscosity_from_flow_speed` | `curb_slope_water_vs_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FP04b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** On a sloped curb, a spilled liquid darted downward fast.
- **C2:** On a sloped curb, a spilled liquid oozed downward slowly.
- **T1:** The puddle consisted of water.
- **T2:** The puddle consisted of motor oil.
- **Notes:** 10w / 10w; 5w / 6w. Matched past-tense twin of `FP04b`.

---

## Skill 2: `temperature_thinning_and_clinging_flow` (`FP05a–FP08i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests how temperature alters viscous liquid flow speed—warming thick syrups, honey, and oils (`honey`, `maple syrup`, `molasses`, `corn syrup`, `cooking oil`, `motor oil`) makes them stream, drip, and spread rapidly while chilling makes them thick and sluggish—and how thin runny liquids drain off vessel walls while viscous liquids leave clinging coatings, plus reverse diagnosis from flow or residue.*

### Sub-scenario 2.1: `warm_vs_chilled_syrup_and_honey` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Warming thick sugary liquids (`honey`, `maple syrup`, `molasses`, `corn syrup`) makes them pour briskly, shed thin drops, and spread quickly, whereas chilling makes them stiff and slow.*

### FP05a (`warm_vs_chilled_syrup_and_honey` | `bottle_warm_vs_chilled_honey` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Clara squeezes warm honey from a bottle.
- **C2:** Clara squeezes chilled honey from a bottle.
- **T1:** The honey streams out easily.
- **T2:** The honey creeps out stiffly.
- **Notes:** 7w / 7w; 5w / 5w. Household squeeze-bottle contrast between warm vs chilled honey; parent for passive `FP05h`.

### FP05b (`warm_vs_chilled_syrup_and_honey` | `pancakes_warm_vs_cold_maple_syrup` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Ben pours warm maple syrup over pancakes.
- **C2:** At camp, Ben pours cold maple syrup over pancakes.
- **T1:** The syrup spreads across quickly.
- **T2:** The syrup bunches up thickly.
- **Notes:** 9w / 9w; 5w / 5w. Camp breakfast contrast between warm vs cold maple syrup; parent for `FP05i`.

### FP05c (`warm_vs_chilled_syrup_and_honey` | `cup_heated_vs_chilled_molasses` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A baker tips heated molasses from a measuring cup.
- **C2:** A baker tips refrigerated molasses from a measuring cup.
- **T1:** The cup empties rapidly.
- **T2:** The cup drains sluggishly.
- **Notes:** 9w / 9w; 4w / 4w. Bakery measuring-cup contrast between heated vs refrigerated molasses.

### FP05d (`warm_vs_chilled_syrup_and_honey` | `truck_warm_vs_chilled_corn_syrup` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Inside a food truck, a cook ladles warm corn syrup.
- **C2:** Inside a food truck, a cook ladles chilled corn syrup.
- **T1:** The ladle sheds thin drops.
- **T2:** The ladle pulls heavy ribbons.
- **Notes:** 10w / 10w; 5w / 5w. Food-truck ladle contrast between warm vs chilled corn syrup.

### FP05e (`warm_vs_chilled_syrup_and_honey` | `stand_heated_vs_cold_honey` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a snack stand, Luis tips heated honey onto waffles.
- **C2:** At a snack stand, Luis tips cold honey onto waffles.
- **T1:** The glaze rushes over every ridge.
- **T2:** The glaze oozes over each ridge.
- **Notes:** 10w / 10w; 6w / 6w. Snack-stand waffle pour contrasting heated vs cold honey.

### FP05f (`warm_vs_chilled_syrup_and_honey` | `jars_warm_vs_cold_molasses_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tilted equally, the left jar holds warm molasses and the right jar holds cold molasses.
- **C2:** Tilted equally, the right jar holds warm molasses and the left jar holds cold molasses.
- **T1:** The left jar pours faster.
- **T2:** The right jar pours faster.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting warm vs cold molasses; parent for `FP05g`.

### FP05g (`warm_vs_chilled_syrup_and_honey` | `jars_warm_vs_cold_molasses_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FP05f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tilted equally, the right jar holds cold molasses and the left jar holds warm molasses.
- **C2:** Tilted equally, the left jar holds cold molasses and the right jar holds warm molasses.
- **T1:** The left jar pours faster.
- **T2:** The right jar pours faster.
- **Notes:** 15w / 15w; 5w / 5w. Strict mention-order twin of `FP05f`, preserving every word while naming cold molasses first.

### FP05h (`warm_vs_chilled_syrup_and_honey` | `bottle_warm_vs_chilled_honey` | `temperature_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FP05a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Warm honey is squeezed from a bottle by Clara.
- **C2:** Chilled honey is squeezed from a bottle by Clara.
- **T1:** The honey streams out easily.
- **T2:** The honey creeps out stiffly.
- **Notes:** 9w / 9w; 5w / 5w. Matched passive-voice twin of `FP05a` holding targets fixed.

### FP05i (`warm_vs_chilled_syrup_and_honey` | `pancakes_warm_vs_cold_maple_syrup` | `temperature_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FP05b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Ben pours warm maple syrup over pancakes.
- **C2:** At camp, Ben pours cold maple syrup over pancakes.
- **T1:** The syrup runs across briskly.
- **T2:** The syrup piles up thickly.
- **Notes:** 9w / 9w; 5w / 5w. Matched target-synonym twin of `FP05b` holding contexts fixed.

---

### Sub-scenario 2.2: `warm_vs_cold_oil_and_thick_fluids` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Warm `cooking oil` and `motor oil` drain briskly through funnels, spouts, and lines and glide easily across pans, whereas chilled oils thicken and move sluggishly.*

### FP06a (`warm_vs_cold_oil_and_thick_fluids` | `funnel_warm_vs_cold_motor_oil` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic drains warm motor oil through a funnel.
- **C2:** A mechanic drains cold motor oil through a funnel.
- **T1:** The funnel clears rapidly.
- **T2:** The funnel trickles sluggishly.
- **Notes:** 9w / 9w; 4w / 4w. Garage funnel drain contrasting warm vs cold motor oil; parent for `FP06g`.

### FP06b (`warm_vs_cold_oil_and_thick_fluids` | `skillet_warm_vs_chilled_cooking_oil` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ava tilts warm cooking oil across a wide skillet.
- **C2:** Ava tilts chilled cooking oil across a wide skillet.
- **T1:** The oil glides across swiftly.
- **T2:** The oil crawls across sluggishly.
- **Notes:** 9w / 9w; 5w / 5w. Skillet-tilting contrast between warm vs chilled cooking oil; zero context negation, parent for `FP06h`.

### FP06c (`warm_vs_cold_oil_and_thick_fluids` | `garage_pump_warm_vs_cold_motor_oil` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a bus garage, a pump moves warm motor oil.
- **C2:** At a bus garage, a pump moves cold motor oil.
- **T1:** The line flows with ease.
- **T2:** The line strains under drag.
- **Notes:** 10w / 10w; 5w / 5w. Bus-garage pump line contrast between warm vs cold motor oil.

### FP06d (`warm_vs_cold_oil_and_thick_fluids` | `stove_warm_vs_cold_cooking_oil` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a camp stove, Omar pours warm cooking oil.
- **C2:** By a camp stove, Omar pours cold cooking oil.
- **T1:** The bottle gushes smoothly.
- **T2:** The bottle dribbles sluggishly.
- **Notes:** 9w / 9w; 4w / 4w. Camp-stove bottle pour contrasting warm vs cold cooking oil.

### FP06e (`warm_vs_cold_oil_and_thick_fluids` | `track_warm_vs_cold_motor_oil` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Beside the track, Eva tips warm motor oil from a jug.
- **C2:** Beside the track, Eva tips cold motor oil from a jug.
- **T1:** The spout shoots a thin stream.
- **T2:** The spout hangs a thick strand.
- **Notes:** 11w / 11w; 6w / 6w. Trackside jug pour contrasting warm vs cold motor oil.

### FP06f (`warm_vs_cold_oil_and_thick_fluids` | `spouts_warm_vs_chilled_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In matched spouts, the left drains warm cooking oil and the right drains chilled cooking oil.
- **C2:** In matched spouts, the right drains warm cooking oil and the left drains chilled cooking oil.
- **T1:** The left spout finishes first.
- **T2:** The right spout finishes first.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting warm vs chilled cooking oil; parent for converse `FP06i`.

### FP06g (`warm_vs_cold_oil_and_thick_fluids` | `funnel_warm_vs_cold_motor_oil` | `temperature_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FP06a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic pours warm motor oil through a funnel.
- **C2:** A mechanic pours cold motor oil through a funnel.
- **T1:** The funnel clears rapidly.
- **T2:** The funnel trickles sluggishly.
- **Notes:** 9w / 9w; 4w / 4w. Matched synonym-predicate twin of `FP06a` replacing `drains` with `pours`.

### FP06h (`warm_vs_cold_oil_and_thick_fluids` | `skillet_warm_vs_chilled_cooking_oil` | `temperature_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FP06b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Ava tilts warm cooking oil across a wide skillet.
- **C2:** Ava tilts chilled cooking oil across a wide skillet.
- **T1:** The oil does not drag slowly.
- **T2:** The oil does not glide swiftly.
- **Notes:** 9w / 9w; 6w / 6w. Matched negated-target twin of `FP06b` with zero negation words in either context.

### FP06i (`warm_vs_cold_oil_and_thick_fluids` | `spouts_warm_vs_chilled_oil_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FP06f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In matched spouts, the left drains warm cooking oil and the right drains chilled cooking oil.
- **C2:** In matched spouts, the right drains warm cooking oil and the left drains chilled cooking oil.
- **T1:** The right spout lags behind.
- **T2:** The left spout lags behind.
- **Notes:** 16w / 16w; 5w / 5w. Matched converse-polarity twin of `FP06f` querying the slower spout.

---

### Sub-scenario 2.3: `wall_clinging_and_draining_coatings` (10 pairs: 6 core + 4 ctrl)
*Plain goal: After emptying or swirling a vessel, thin runny liquids (`water`, `rubbing alcohol`, `vinegar`, `apple juice`, `iced tea`) run cleanly off inner walls, whereas viscous liquids (`honey`, `wet paint`, `maple syrup`, `motor oil`, `corn syrup`, `molasses`) cling in thick trails and coats.*

### FP07a (`wall_clinging_and_draining_coatings` | `jar_walls_water_vs_honey` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Hana dumps water out of a tall jar.
- **C2:** Hana dumps honey out of a tall jar.
- **T1:** The inner walls drain nearly clear.
- **T2:** The inner walls stay thickly coated.
- **Notes:** 8w / 8w; 6w / 6w. Household jar drainage contrast between water vs honey; parent for `FP07g`.

### FP07b (`wall_clinging_and_draining_coatings` | `bucket_alcohol_vs_wet_paint` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A painter swirls rubbing alcohol inside a bucket and pours.
- **C2:** A painter swirls wet paint inside a bucket and pours.
- **T1:** The sides leave a faint sheen.
- **T2:** The sides keep a thick coat.
- **Notes:** 10w / 10w; 6w / 6w. Paint-bucket wall-clinging contrast between rubbing alcohol vs wet paint; zero context negation, parent for `FP07h`.

### FP07c (`wall_clinging_and_draining_coatings` | `canteen_vinegar_vs_maple_syrup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a creek, Leo tips vinegar out of a canteen.
- **C2:** By a creek, Leo tips maple syrup out of a canteen.
- **T1:** The liquid runs right off.
- **T2:** The liquid sticks along the wall.
- **Notes:** 10w / 11w; 5w / 6w. Creekside canteen wall-residue contrast between vinegar vs maple syrup; parent for past-tense `FP07i`.

### FP07d (`wall_clinging_and_draining_coatings` | `pan_water_vs_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a service pit, a mechanic drains water from a pan.
- **C2:** At a service pit, a mechanic drains motor oil from a pan.
- **T1:** The pan sheds light droplets.
- **T2:** The pan retains oily residue.
- **Notes:** 11w / 12w; 5w / 5w. Service-pit drain-pan contrast between water vs motor oil.

### FP07e (`wall_clinging_and_draining_coatings` | `bottle_apple_juice_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After practice, Mia empties apple juice from a squeeze bottle.
- **C2:** After practice, Mia empties corn syrup from a squeeze bottle.
- **T1:** The residue slips off fast.
- **T2:** The residue hangs on long.
- **Notes:** 10w / 10w; 5w / 5w. Practice-bottle drainage contrast between apple juice vs corn syrup.

### FP07f (`wall_clinging_and_draining_coatings` | `bowls_iced_tea_vs_molasses_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Swirled and emptied, the left bowl held iced tea and the right bowl held molasses.
- **C2:** Swirled and emptied, the right bowl held iced tea and the left bowl held molasses.
- **T1:** The right bowl carries heavy trails.
- **T2:** The left bowl carries heavy trails.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting iced tea vs molasses residue; parent for converse `FP07j`.

### FP07g (`wall_clinging_and_draining_coatings` | `jar_walls_water_vs_honey` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FP07a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Hana empties water out of a tall jar.
- **C2:** Hana empties honey out of a tall jar.
- **T1:** The inner walls drain nearly clear.
- **T2:** The inner walls stay thickly coated.
- **Notes:** 8w / 8w; 6w / 6w. Matched synonym-predicate twin of `FP07a` replacing `dumps` with `empties`.

### FP07h (`wall_clinging_and_draining_coatings` | `bucket_alcohol_vs_wet_paint` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FP07b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A painter swirls rubbing alcohol inside a bucket and pours.
- **C2:** A painter swirls wet paint inside a bucket and pours.
- **T1:** The sides do not hold thick streaks.
- **T2:** The sides do not turn nearly clean.
- **Notes:** 10w / 10w; 7w / 7w. Matched negated-target twin of `FP07b` with zero negation words in either context.

### FP07i (`wall_clinging_and_draining_coatings` | `canteen_vinegar_vs_maple_syrup` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FP07c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a creek, Leo tipped vinegar out of a canteen.
- **C2:** By a creek, Leo tipped maple syrup out of a canteen.
- **T1:** The liquid ran right off.
- **T2:** The liquid stuck along the wall.
- **Notes:** 10w / 11w; 5w / 6w. Matched past-tense twin of `FP07c`.

### FP07j (`wall_clinging_and_draining_coatings` | `bowls_iced_tea_vs_molasses_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FP07f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Swirled and emptied, the left bowl held iced tea and the right bowl held molasses.
- **C2:** Swirled and emptied, the right bowl held iced tea and the left bowl held molasses.
- **T1:** The left bowl looks nearly clean.
- **T2:** The right bowl looks nearly clean.
- **Notes:** 15w / 15w; 6w / 6w. Matched converse-polarity twin of `FP07f` querying the clean-draining bowl.

---

### Sub-scenario 2.4: `reverse_temperature_or_coating_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a known viscous liquid (`maple syrup`, `motor oil`, `honey`) streams easily vs. creeps stiffly diagnoses whether it is warm or cold, while observing whether a drained liquid leaves clean walls vs. clinging coats diagnoses either the hidden substance (`water` vs `corn syrup`, `rubbing alcohol` vs `wet paint`) or its viscosity.*

### FP08a (`reverse_temperature_or_coating_diagnosis` | `plate_maple_syrup_temp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tipped over a plate, the maple syrup streams out effortlessly.
- **C2:** Tipped over a plate, the maple syrup creeps out stiffly.
- **T1:** The maple syrup started out warm.
- **T2:** The maple syrup started out cold.
- **Notes:** 10w / 10w; 6w / 6w. Reverse temperature diagnosis from maple syrup pour speed; parent for `FP08h`.

### FP08b (`reverse_temperature_or_coating_diagnosis` | `funnel_motor_oil_temp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Drained through a funnel, the motor oil clears in seconds.
- **C2:** Drained through a funnel, the motor oil trickles for minutes.
- **T1:** The motor oil stays warm inside.
- **T2:** The motor oil stays cold inside.
- **Notes:** 10w / 10w; 6w / 6w. Reverse temperature diagnosis from motor oil drain time; parent for past-tense `FP08i`.

### FP08c (`reverse_temperature_or_coating_diagnosis` | `jar_wall_water_vs_corn_syrup_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Emptied from a tall jar, a clear liquid leaves clean walls.
- **C2:** Emptied from a tall jar, a clear liquid coats every wall.
- **T1:** The jar held water.
- **T2:** The jar held corn syrup.
- **Notes:** 11w / 11w; 4w / 5w. Reverse substance diagnosis from clean vs coated jar walls.

### FP08d (`reverse_temperature_or_coating_diagnosis` | `tin_alcohol_vs_wet_paint_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Poured from a tin, the liquid leaves only light drops inside.
- **C2:** Poured from a tin, the liquid leaves heavy clinging streaks inside.
- **T1:** The tin contained rubbing alcohol.
- **T2:** The tin contained wet paint.
- **Notes:** 11w / 11w; 5w / 5w. Reverse substance diagnosis from light drops vs clinging streaks.

### FP08e (`reverse_temperature_or_coating_diagnosis` | `cup_wall_viscosity_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Swirled inside a cup, the liquid runs straight back down.
- **C2:** Swirled inside a cup, the liquid clings along every side.
- **T1:** The fluid shows low viscosity.
- **T2:** The fluid shows high viscosity.
- **Notes:** 10w / 10w; 5w / 5w. Reverse viscosity diagnosis from clean runback vs wall clinging.

### FP08f (`reverse_temperature_or_coating_diagnosis` | `jars_warm_honey_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Pouring honey equally, the left jar streams briskly and the right jar oozes slowly.
- **C2:** Pouring honey equally, the right jar streams briskly and the left jar oozes slowly.
- **T1:** The left jar keeps warm honey.
- **T2:** The right jar keeps warm honey.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which jar holds warm honey; parent for `FP08g`.

### FP08g (`reverse_temperature_or_coating_diagnosis` | `jars_warm_honey_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=FP08f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Pouring honey equally, the right jar oozes slowly and the left jar streams briskly.
- **C2:** Pouring honey equally, the left jar oozes slowly and the right jar streams briskly.
- **T1:** The left jar keeps warm honey.
- **T2:** The right jar keeps warm honey.
- **Notes:** 14w / 14w; 6w / 6w. Strict mention-order twin of `FP08f`, preserving every word while naming the cold slow jar first.

### FP08h (`reverse_temperature_or_coating_diagnosis` | `plate_maple_syrup_temp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FP08a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tipped over a plate, the maple syrup streams out effortlessly.
- **C2:** Tipped over a plate, the maple syrup creeps out stiffly.
- **T1:** The maple syrup was heated first.
- **T2:** The maple syrup was chilled first.
- **Notes:** 10w / 10w; 6w / 6w. Matched target-synonym twin of `FP08a` holding contexts fixed.

### FP08i (`reverse_temperature_or_coating_diagnosis` | `funnel_motor_oil_temp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FP08b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Drained through a funnel, the motor oil cleared in seconds.
- **C2:** Drained through a funnel, the motor oil trickled for minutes.
- **T1:** The motor oil stayed warm inside.
- **T2:** The motor oil stayed cold inside.
- **Notes:** 10w / 10w; 6w / 6w. Matched past-tense twin of `FP08b`.

---

## Skill 3: `granular_pouring_clumping_and_jamming` (`FP09a–FP12i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests how granular materials dynamically pour, clump, or jam inside open outlets—fine dry powders and grains (`table salt`, `dry sand`, `cornmeal`, `sawdust`, `chalk dust`, `granulated sugar`, `flour`, `cocoa powder`, `baking soda`, `powdered sugar`, `cornstarch`) stream through open narrow funnels, spouts, and shakers, whereas coarse particulates (`dried beans`, `wood chips`, `popcorn kernels`, `gravel`, `plastic beads`, `dried lentils`, `dry rice`) or damp clumps arch and jam until shaken or tapped free, plus reverse diagnosis from smooth flow vs. jamming or clumping.*

### Sub-scenario 3.1: `coarse_bridging_vs_fine_pouring` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Through an open narrow funnel, spout, feeder, chute, or nozzle, fine dry grains stream steadily while coarse particulates wedge and jam.*

### FP09a (`coarse_bridging_vs_fine_pouring` | `funnel_salt_vs_dried_beans` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah pours table salt into an open narrow funnel.
- **C2:** Noah pours dried beans into an open narrow funnel.
- **T1:** The grains stream straight through.
- **T2:** The pieces wedge tight inside.
- **Notes:** 9w / 9w; 5w / 5w. Household funnel contrast between fine table salt vs coarse dried beans; parent for passive `FP09h`.

### FP09b (`coarse_bridging_vs_fine_pouring` | `spout_sawdust_vs_wood_chips` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carpenter feeds sawdust down an open slim spout.
- **C2:** A carpenter feeds wood chips down an open slim spout.
- **T1:** The load slides out steadily.
- **T2:** The load jams across the neck.
- **Notes:** 9w / 10w; 5w / 6w. Workshop spout contrast between sawdust vs coarse wood chips; parent for `FP09i`.

### FP09c (`coarse_bridging_vs_fine_pouring` | `feeder_cornmeal_vs_popcorn_kernels` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Along a trail, Kate pours cornmeal into an open narrow feeder.
- **C2:** Along a trail, Kate pours popcorn kernels into an open narrow feeder.
- **T1:** The feeder runs smoothly.
- **T2:** The feeder stalls tight.
- **Notes:** 11w / 12w; 4w / 4w. Trail feeder contrast between fine cornmeal vs coarse popcorn kernels.

### FP09d (`coarse_bridging_vs_fine_pouring` | `chute_dry_sand_vs_gravel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Beside a curb, a crew feeds dry sand into an open narrow chute.
- **C2:** Beside a curb, a crew feeds gravel into an open narrow chute.
- **T1:** The chute drains at once.
- **T2:** The chute clogs near the tip.
- **Notes:** 13w / 12w; 5w / 6w. Curbside chute contrast between dry sand vs gravel.

### FP09e (`coarse_bridging_vs_fine_pouring` | `nozzle_chalk_dust_vs_plastic_beads` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** On a field, Ravi shakes chalk dust through an open small nozzle.
- **C2:** On a field, Ravi shakes plastic beads through an open small nozzle.
- **T1:** The nozzle puffs out freely.
- **T2:** The nozzle blocks inside quickly.
- **Notes:** 12w / 12w; 5w / 5w. Field-marker nozzle contrast between chalk dust vs plastic beads.

### FP09f (`coarse_bridging_vs_fine_pouring` | `funnels_sugar_vs_lentils_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Through open narrow funnels, the left gets granulated sugar and the right gets dried lentils.
- **C2:** Through open narrow funnels, the right gets granulated sugar and the left gets dried lentils.
- **T1:** The left funnel clears first.
- **T2:** The right funnel clears first.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting granulated sugar vs dried lentils; parent for `FP09g`.

### FP09g (`coarse_bridging_vs_fine_pouring` | `funnels_sugar_vs_lentils_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=FP09f` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Through open narrow funnels, the right gets dried lentils and the left gets granulated sugar.
- **C2:** Through open narrow funnels, the left gets dried lentils and the right gets granulated sugar.
- **T1:** The left funnel clears first.
- **T2:** The right funnel clears first.
- **Notes:** 15w / 15w; 5w / 5w. Strict mention-order twin of `FP09f`, preserving every word while naming dried lentils first.

### FP09h (`coarse_bridging_vs_fine_pouring` | `funnel_salt_vs_dried_beans` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=FP09a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Table salt is poured into an open narrow funnel by Noah.
- **C2:** Dried beans are poured into an open narrow funnel by Noah.
- **T1:** The grains stream straight through.
- **T2:** The pieces wedge tight inside.
- **Notes:** 11w / 11w; 5w / 5w. Matched passive-voice twin of `FP09a` holding targets fixed.

### FP09i (`coarse_bridging_vs_fine_pouring` | `spout_sawdust_vs_wood_chips` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=FP09b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carpenter feeds sawdust down an open slim spout.
- **C2:** A carpenter feeds wood chips down an open slim spout.
- **T1:** The load drops out freely.
- **T2:** The load locks across the neck.
- **Notes:** 9w / 10w; 5w / 6w. Matched target-synonym twin of `FP09b` holding contexts fixed.

---

### Sub-scenario 3.2: `damp_clumping_vs_dry_free_flow` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Dry powders and grains stream smoothly out of shakers, scoops, funnels, sifters, and spouts, whereas damp batches of the same material clump together and block flow.*

### FP10a (`damp_clumping_vs_dry_free_flow` | `shaker_dry_vs_damp_salt` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Zoe shakes dry table salt from an open shaker.
- **C2:** Zoe shakes damp table salt from an open shaker.
- **T1:** The salt sprinkles out evenly.
- **T2:** The salt clumps behind the holes.
- **Notes:** 9w / 9w; 5w / 6w. Household salt-shaker contrast between dry vs damp table salt; parent for `FP10g`.

### FP10b (`damp_clumping_vs_dry_free_flow` | `scoop_dry_vs_damp_flour` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A baker tips dry flour from a narrow scoop.
- **C2:** A baker tips damp flour from a narrow scoop.
- **T1:** The powder falls in loose clouds.
- **T2:** The powder sticks inside the scoop.
- **Notes:** 9w / 9w; 6w / 6w. Bakery scoop contrast between dry vs damp flour; zero context negation, parent for `FP10h`.

### FP10c (`damp_clumping_vs_dry_free_flow` | `funnel_dry_vs_damp_sand` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Near a sandbox, Iris pours dry sand through an open funnel.
- **C2:** Near a sandbox, Iris pours damp sand through an open funnel.
- **T1:** The grains rush through the tip.
- **T2:** The clumps pack inside the cone.
- **Notes:** 11w / 11w; 6w / 6w. Sandbox funnel contrast between dry vs damp sand.

### FP10d (`damp_clumping_vs_dry_free_flow` | `sifter_dry_vs_damp_cocoa` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Inside a cafe van, Hugo spoons dry cocoa powder through a sifter.
- **C2:** Inside a cafe van, Hugo spoons damp cocoa powder through a sifter.
- **T1:** The dust drops steadily below.
- **T2:** The paste crusts across the screen.
- **Notes:** 12w / 12w; 5w / 6w. Cafe-van sifter contrast between dry vs damp cocoa powder.

### FP10e (`damp_clumping_vs_dry_free_flow` | `spout_dry_vs_damp_baking_soda` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At a camp table, Finn tilts dry baking soda from an open spout.
- **C2:** At a camp table, Finn tilts damp baking soda from an open spout.
- **T1:** The powder streams out smoothly.
- **T2:** The lumps hang inside the spout.
- **Notes:** 13w / 13w; 5w / 6w. Camp-table contrast between dry vs damp baking soda.

### FP10f (`damp_clumping_vs_dry_free_flow` | `jars_dry_vs_damp_sugar_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Shaken equally, the left jar holds dry powdered sugar and the right jar holds damp powdered sugar.
- **C2:** Shaken equally, the right jar holds dry powdered sugar and the left jar holds damp powdered sugar.
- **T1:** The left jar empties faster.
- **T2:** The right jar empties faster.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting dry vs damp powdered sugar; parent for converse `FP10i`.

### FP10g (`damp_clumping_vs_dry_free_flow` | `shaker_dry_vs_damp_salt` | `condition_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FP10a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Zoe tips dry table salt from an open shaker.
- **C2:** Zoe tips damp table salt from an open shaker.
- **T1:** The salt sprinkles out evenly.
- **T2:** The salt clumps behind the holes.
- **Notes:** 9w / 9w; 5w / 6w. Matched synonym-predicate twin of `FP10a` replacing `shakes` with `tips`.

### FP10h (`damp_clumping_vs_dry_free_flow` | `scoop_dry_vs_damp_flour` | `condition_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FP10b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A baker tips dry flour from a narrow scoop.
- **C2:** A baker tips damp flour from a narrow scoop.
- **T1:** The powder does not stick inside.
- **T2:** The powder does not fall loose.
- **Notes:** 9w / 9w; 6w / 6w. Matched negated-target twin of `FP10b` with zero negation words in either context.

### FP10i (`damp_clumping_vs_dry_free_flow` | `jars_dry_vs_damp_sugar_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FP10f` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Shaken equally, the left jar holds dry powdered sugar and the right jar holds damp powdered sugar.
- **C2:** Shaken equally, the right jar holds dry powdered sugar and the left jar holds damp powdered sugar.
- **T1:** The right jar clogs up.
- **T2:** The left jar clogs up.
- **Notes:** 17w / 17w; 5w / 5w. Matched converse-polarity twin of `FP10f` querying the clumped jar.

---

### Sub-scenario 3.3: `breaking_jams_by_tapping_and_shaking` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Tapping, shaking, jiggling, thumping, or rapping a bridged open funnel, hopper, bottle, chute, or dispenser collapses the granular arch so flow resumes, whereas leaving it still keeps the jam locked.*

### FP11a (`breaking_jams_by_tapping_and_shaking` | `funnel_lentils_tap_vs_still` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dried lentils wedge in an open funnel, so Theo taps the side.
- **C2:** Dried lentils wedge in an open funnel, so Theo leaves it still.
- **T1:** The arch breaks and flow resumes.
- **T2:** The jam holds tight in place.
- **Notes:** 12w / 12w; 6w / 6w. Household funnel unjamming contrast between tapping vs leaving still; parent for `FP11g`.

### FP11b (`breaking_jams_by_tapping_and_shaking` | `hopper_wood_chips_shake_vs_watch` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Wood chips bridge inside an open hopper, and Sara shakes the frame.
- **C2:** Wood chips bridge inside an open hopper, and Sara watches the frame.
- **T1:** The chips spill downward again.
- **T2:** The chips stay locked overhead.
- **Notes:** 12w / 12w; 5w / 5w. Workshop hopper unjamming contrast between shaking vs watching; zero context negation, parent for `FP11h`.

### FP11c (`breaking_jams_by_tapping_and_shaking` | `bottle_dry_rice_jiggle_vs_steady` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Dry rice jams inside an open trail bottle, so Jude jiggles the neck.
- **C2:** Dry rice jams inside an open trail bottle, so Jude holds it steady.
- **T1:** The grains loosen and pour out.
- **T2:** The grains remain wedged tight.
- **Notes:** 13w / 13w; 6w / 5w. Trail-bottle unjamming contrast between jiggling vs holding steady; parent for past-tense `FP11i`.

### FP11d (`breaking_jams_by_tapping_and_shaking` | `chute_gravel_thump_vs_still` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Gravel bridges in an open truck chute, so a driver thumps the wall.
- **C2:** Gravel bridges in an open truck chute, so a driver stands still nearby.
- **T1:** The stones tumble out below.
- **T2:** The stones cling firmly above.
- **Notes:** 13w / 13w; 5w / 5w. Truck-chute unjamming contrast between thumping vs standing still.

### FP11e (`breaking_jams_by_tapping_and_shaking` | `dispenser_kernels_rap_vs_wait` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Popcorn kernels stall inside an open dispenser, so Rosa raps the chute.
- **C2:** Popcorn kernels stall inside an open dispenser, so Rosa waits quietly nearby.
- **T1:** The kernels drop into motion.
- **T2:** The kernels freeze inside the neck.
- **Notes:** 12w / 12w; 5w / 6w. Dispenser unjamming contrast between rapping vs waiting quietly.

### FP11f (`breaking_jams_by_tapping_and_shaking` | `funnels_beads_tap_vs_still_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Both open funnels jam with plastic beads; Kyle taps the left and leaves the right still.
- **C2:** Both open funnels jam with plastic beads; Kyle taps the right and leaves the left still.
- **T1:** The left funnel clears first.
- **T2:** The right funnel clears first.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting tapped vs untouched jammed funnel; parent for converse `FP11j`.

### FP11g (`breaking_jams_by_tapping_and_shaking` | `funnel_lentils_tap_vs_still` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=FP11a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dried lentils wedge in an open funnel, so Theo knocks the side.
- **C2:** Dried lentils wedge in an open funnel, so Theo leaves it still.
- **T1:** The arch breaks and flow resumes.
- **T2:** The jam holds tight in place.
- **Notes:** 12w / 12w; 6w / 6w. Matched synonym-predicate twin of `FP11a` replacing `taps` with `knocks`.

### FP11h (`breaking_jams_by_tapping_and_shaking` | `hopper_wood_chips_shake_vs_watch` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=FP11b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Wood chips bridge inside an open hopper, and Sara shakes the frame.
- **C2:** Wood chips bridge inside an open hopper, and Sara watches the frame.
- **T1:** The chips do not stay locked.
- **T2:** The chips do not spill downward.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `FP11b` with zero negation words in either context.

### FP11i (`breaking_jams_by_tapping_and_shaking` | `bottle_dry_rice_jiggle_vs_steady` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=FP11c` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Dry rice jammed inside an open trail bottle, so Jude jiggled the neck.
- **C2:** Dry rice jammed inside an open trail bottle, so Jude held it steady.
- **T1:** The grains loosened and poured out.
- **T2:** The grains remained wedged tight.
- **Notes:** 13w / 13w; 6w / 5w. Matched past-tense twin of `FP11c`.

### FP11j (`breaking_jams_by_tapping_and_shaking` | `funnels_beads_tap_vs_still_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=FP11f` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Both open funnels jam with plastic beads; Kyle taps the left and leaves the right still.
- **C2:** Both open funnels jam with plastic beads; Kyle taps the right and leaves the left still.
- **T1:** The right funnel stays jammed.
- **T2:** The left funnel stays jammed.
- **Notes:** 16w / 16w; 5w / 5w. Matched converse-polarity twin of `FP11f` querying the still-jammed funnel.

---

### Sub-scenario 3.4: `reverse_granular_flow_and_jam_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether an open shaker, chute, feeder, spout, funnel, or scoop flows smoothly vs. packs or bridges internally diagnoses either dry vs. damp condition (`table salt`, `cornstarch`), fine vs. coarse grade, or the hidden granular material (`dry sand` vs `gravel`, `cornmeal` vs `popcorn kernels`, `sawdust` vs `wood chips`).*

### FP12a (`reverse_granular_flow_and_jam_diagnosis` | `shaker_salt_dry_vs_damp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken from an open cap, the table salt rains down evenly.
- **C2:** Shaken from an open cap, the table salt packs behind the holes.
- **T1:** The table salt feels dry.
- **T2:** The table salt feels damp.
- **Notes:** 11w / 12w; 5w / 5w. Reverse moisture diagnosis from shaker flow vs packing; parent for `FP12h`.

### FP12b (`reverse_granular_flow_and_jam_diagnosis` | `chute_sand_vs_gravel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Poured into an open narrow chute, the load streams smoothly out.
- **C2:** Poured into an open narrow chute, the load wedges tight inside.
- **T1:** The chute carries dry sand.
- **T2:** The chute carries gravel.
- **Notes:** 11w / 11w; 5w / 4w. Reverse substance diagnosis from open-chute flow vs bridging; parent for past-tense `FP12i`.

### FP12c (`reverse_granular_flow_and_jam_diagnosis` | `feeder_cornmeal_vs_kernels_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Tipped through an open narrow feeder, the load pours out smoothly.
- **C2:** Tipped through an open narrow feeder, the load arches across the neck.
- **T1:** The feeder holds cornmeal.
- **T2:** The feeder holds popcorn kernels.
- **Notes:** 11w / 12w; 4w / 5w. Reverse substance diagnosis from open-feeder flow vs arching.

### FP12d (`reverse_granular_flow_and_jam_diagnosis` | `spout_sawdust_vs_wood_chips_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Fed through an open slim spout, the bits slide through steadily.
- **C2:** Fed through an open slim spout, the bits lock across the mouth.
- **T1:** The bin stores sawdust.
- **T2:** The bin stores wood chips.
- **Notes:** 11w / 12w; 4w / 5w. Reverse substance diagnosis from open-spout sliding vs locking.

### FP12e (`reverse_granular_flow_and_jam_diagnosis` | `funnel_fine_vs_coarse_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Dropped down an open narrow funnel, the dry pieces stream right through.
- **C2:** Dropped down an open narrow funnel, the dry pieces bridge and stop.
- **T1:** The batch contains fine grains.
- **T2:** The batch contains coarse chunks.
- **Notes:** 12w / 12w; 5w / 5w. Reverse grain-size diagnosis from open-funnel flow vs bridging.

### FP12f (`reverse_granular_flow_and_jam_diagnosis` | `scoops_cornstarch_dry_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tipping open scoops of cornstarch, the left pours loose and the right clings in lumps.
- **C2:** Tipping open scoops of cornstarch, the right pours loose and the left clings in lumps.
- **T1:** The left scoop keeps dry cornstarch.
- **T2:** The right scoop keeps dry cornstarch.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which scoop holds dry cornstarch; parent for `FP12g`.

### FP12g (`reverse_granular_flow_and_jam_diagnosis` | `scoops_cornstarch_dry_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=FP12f` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Tipping open scoops of cornstarch, the right clings in lumps and the left pours loose.
- **C2:** Tipping open scoops of cornstarch, the left clings in lumps and the right pours loose.
- **T1:** The left scoop keeps dry cornstarch.
- **T2:** The right scoop keeps dry cornstarch.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `FP12f`, preserving every word while naming the clumped scoop first.

### FP12h (`reverse_granular_flow_and_jam_diagnosis` | `shaker_salt_dry_vs_damp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=FP12a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken from an open cap, the table salt rains down evenly.
- **C2:** Shaken from an open cap, the table salt packs behind the holes.
- **T1:** The table salt contains dry grains.
- **T2:** The table salt contains damp clumps.
- **Notes:** 11w / 12w; 6w / 6w. Matched target-synonym twin of `FP12a` holding contexts fixed.

### FP12i (`reverse_granular_flow_and_jam_diagnosis` | `chute_sand_vs_gravel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=FP12b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Poured into an open narrow chute, the load streamed smoothly out.
- **C2:** Poured into an open narrow chute, the load wedged tight inside.
- **T1:** The chute carried dry sand.
- **T2:** The chute carried gravel.
- **Notes:** 11w / 11w; 5w / 4w. Matched past-tense twin of `FP12b`.

---

## Skill 4: `flow_and_clogging_dissociation` (`FP13a–FP16l`, 4 sub-scenarios, 47 pairs, 2 grids)

*Plain definition: Decouples liquid flow speed and granular pouring/jamming from misleading surface cues—dark or cloudy opacity vs. viscosity (`black coffee`, `black ink`, `muddy water`, `chocolate milk`, `cranberry juice`, `orange juice`, `milk` vs. `corn syrup`, `honey`, `cooking oil`, `maple syrup`), slick/smooth surface feel vs. flow speed and granular jamming (liquids vs. `plastic beads`, `dried beans`, `popcorn kernels`, `dried lentils` vs. rough `dry sand`, `sawdust`, `cornmeal`, `table salt`), fine damp powder clumping vs. dry grain pouring, and vessel size vs. viscosity and warming under matched spout geometry—with two strict 2×2 `cue_alignment × mention_order` grids (`FP13`, `FP16`).*

### Sub-scenario 4.1: `dark_or_cloudy_vs_flow_speed` (12 pairs: 8 core + 4 ctrl; Grid `FP13`)
*Plain goal: Breaks the dark-or-cloudy-equals-thick shortcut—dark or opaque runny liquids (`black coffee`, `black ink`, `muddy water`, `chocolate milk`, `cranberry juice`, `orange juice`, `milk`) pour and spread rapidly, whereas clear or pale syrups (`corn syrup`, `honey`, `cooking oil`, `maple syrup`) flow slowly.*

### FP13a (`dark_or_cloudy_vs_flow_speed` | `spout_color_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=FP13b` | `grid=FP13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tipped equally, the left spout pours clear water and the right spout pours dark molasses.
- **C2:** Tipped equally, the right spout pours clear water and the left spout pours dark molasses.
- **T1:** The left spout drains faster.
- **T2:** The right spout drains faster.
- **Notes:** 15w / 15w; 5w / 5w. Grid `FP13` aligned cell (`clear` aligns with faster flow, `dark` with slower), correct entity first; parent for `FP13i`.

### FP13b (`dark_or_cloudy_vs_flow_speed` | `spout_color_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=FP13a` | `grid=FP13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tipped equally, the left spout pours dark black coffee and the right spout pours clear corn syrup.
- **C2:** Tipped equally, the right spout pours dark black coffee and the left spout pours clear corn syrup.
- **T1:** The left spout drains faster.
- **T2:** The right spout drains faster.
- **Notes:** 17w / 17w; 5w / 5w. Grid `FP13` conflicting cell (`dark` conflicts with faster flow, `clear` with slower), correct entity first; parent for `FP13j`.

### FP13c (`dark_or_cloudy_vs_flow_speed` | `tile_black_ink_vs_pale_honey` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Nadia tips dark black ink down a tilted tile.
- **C2:** Nadia tips pale honey down a tilted tile.
- **T1:** The streak gushes downward.
- **T2:** The streak creeps downward.
- **Notes:** 9w / 8w; 4w / 4w. Conflicting dissociation contrasting dark runny black ink vs pale honey; parent for passive `FP13k`.

### FP13d (`dark_or_cloudy_vs_flow_speed` | `slab_muddy_water_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Liam pours cloudy muddy water onto a slanted slab.
- **C2:** Liam pours clear corn syrup onto a slanted slab.
- **T1:** The liquid rushes down the slab.
- **T2:** The liquid crawls down the slab.
- **Notes:** 9w / 9w; 6w / 6w. Conflicting dissociation contrasting cloudy muddy water vs clear corn syrup; parent for `FP13l`.

### FP13e (`dark_or_cloudy_vs_flow_speed` | `tray_choc_milk_vs_pale_honey` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Beside the bleachers, Priya drops dark chocolate milk onto a flat tray.
- **C2:** Beside the bleachers, Priya drops pale honey onto a flat tray.
- **T1:** The spill splashes wide immediately.
- **T2:** The spill oozes outward slowly.
- **Notes:** 12w / 11w; 5w / 5w. Conflicting dissociation contrasting dark chocolate milk vs pale honey spreading.

### FP13f (`dark_or_cloudy_vs_flow_speed` | `funnel_cranberry_vs_cooking_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a stand, Gavin feeds deep cranberry juice through an open funnel.
- **C2:** At a stand, Gavin feeds pale cooking oil through an open funnel.
- **T1:** The funnel clears within seconds.
- **T2:** The funnel drags for minutes.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting dissociation contrasting deep cranberry juice vs pale cooking oil.

### FP13g (`dark_or_cloudy_vs_flow_speed` | `ladle_cloudy_orange_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tessa lifts a ladle dipped in cloudy orange juice.
- **C2:** Tessa lifts a ladle dipped in clear corn syrup.
- **T1:** The ladle sheds drops briskly.
- **T2:** The ladle hangs heavy strands.
- **Notes:** 9w / 9w; 5w / 5w. Conflicting dissociation contrasting cloudy orange juice vs clear corn syrup dripping.

### FP13h (`dark_or_cloudy_vs_flow_speed` | `bench_opaque_milk_vs_maple_syrup` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** On a sloped camp bench, opaque milk hits the crest.
- **C2:** On a sloped camp bench, golden maple syrup hits the crest.
- **T1:** The drop races toward bottom.
- **T2:** The drop lags near top.
- **Notes:** 10w / 11w; 5w / 5w. Conflicting dissociation contrasting opaque milk vs golden maple syrup.

### FP13i (`dark_or_cloudy_vs_flow_speed` | `spout_color_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=FP13a` | `grid=FP13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Tipped equally, the right spout pours dark molasses and the left spout pours clear water.
- **C2:** Tipped equally, the left spout pours dark molasses and the right spout pours clear water.
- **T1:** The left spout drains faster.
- **T2:** The right spout drains faster.
- **Notes:** 15w / 15w; 5w / 5w. Grid `FP13` aligned cell, correct entity second.

### FP13j (`dark_or_cloudy_vs_flow_speed` | `spout_color_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=FP13b` | `grid=FP13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tipped equally, the right spout pours clear corn syrup and the left spout pours dark black coffee.
- **C2:** Tipped equally, the left spout pours clear corn syrup and the right spout pours dark black coffee.
- **T1:** The left spout drains faster.
- **T2:** The right spout drains faster.
- **Notes:** 17w / 17w; 5w / 5w. Grid `FP13` conflicting cell, correct entity second.

### FP13k (`dark_or_cloudy_vs_flow_speed` | `tile_black_ink_vs_pale_honey` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=FP13c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Dark black ink is tipped down a tilted tile by Nadia.
- **C2:** Pale honey is tipped down a tilted tile by Nadia.
- **T1:** The streak gushes downward.
- **T2:** The streak creeps downward.
- **Notes:** 11w / 10w; 4w / 4w. Matched passive-voice twin of `FP13c` holding targets fixed.

### FP13l (`dark_or_cloudy_vs_flow_speed` | `slab_muddy_water_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=FP13d` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Liam spills cloudy muddy water onto a slanted slab.
- **C2:** Liam spills clear corn syrup onto a slanted slab.
- **T1:** The liquid rushes down the slab.
- **T2:** The liquid crawls down the slab.
- **Notes:** 9w / 9w; 6w / 6w. Matched synonym-predicate twin of `FP13d` replacing `pours` with `spills`.

---

### Sub-scenario 4.2: `smooth_or_slick_cue_vs_flow_and_jamming` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Breaks the smooth-or-slick-flows-faster shortcut across both liquids and granular solids—slick `motor oil` and `cooking oil` flow slower than non-oily runny liquids (`rubbing alcohol`, `clear broth`, `vinegar`, `apple juice`), while smooth coarse pieces (`plastic beads`, `dried beans`, `popcorn kernels`, `dried lentils`) jam inside open narrow outlets that rough or gritty fine grains (`dry sand`, `sawdust`, `cornmeal`, `table salt`) pour right through.*

### FP14a (`smooth_or_slick_cue_vs_flow_and_jamming` | `funnel_alcohol_vs_slick_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Diego pours rubbing alcohol into an open narrow funnel.
- **C2:** Diego pours slick motor oil into an open narrow funnel.
- **T1:** The funnel empties briskly.
- **T2:** The funnel trickles sluggishly.
- **Notes:** 9w / 10w; 4w / 4w. Conflicting dissociation contrasting non-oily rubbing alcohol vs slick motor oil; parent for `FP14i`.

### FP14b (`smooth_or_slick_cue_vs_flow_and_jamming` | `spout_rough_sand_vs_smooth_beads` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Near a court, Cora pours rough dry sand into an open slim spout.
- **C2:** Near a court, Cora pours smooth plastic beads into an open slim spout.
- **T1:** The load streams right through.
- **T2:** The load wedges inside fast.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting granular dissociation contrasting rough dry sand vs smooth plastic beads; zero context negation, parent for `FP14j`.

### FP14c (`smooth_or_slick_cue_vs_flow_and_jamming` | `tray_broth_vs_slick_cooking_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** On a tilted tray, clear broth splashes near the top.
- **C2:** On a tilted tray, slick cooking oil splashes near the top.
- **T1:** The runoff speeds down the tray.
- **T2:** The runoff crawls down the tray.
- **Notes:** 10w / 11w; 6w / 6w. Conflicting liquid dissociation contrasting clear broth vs slick cooking oil; parent for past-tense `FP14l`.

### FP14d (`smooth_or_slick_cue_vs_flow_and_jamming` | `chute_gritty_sawdust_vs_smooth_beans` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A joiner feeds gritty sawdust down an open narrow chute.
- **C2:** A joiner feeds smooth dried beans down an open narrow chute.
- **T1:** The chute slides freely.
- **T2:** The chute jams tight.
- **Notes:** 10w / 11w; 4w / 4w. Conflicting granular dissociation contrasting gritty sawdust vs smooth dried beans.

### FP14e (`smooth_or_slick_cue_vs_flow_and_jamming` | `plate_vinegar_vs_slick_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a bus bay, Malik drops vinegar onto a level plate.
- **C2:** At a bus bay, Malik drops slick motor oil onto a level plate.
- **T1:** The puddle fans out wide.
- **T2:** The puddle mounds up slowly.
- **Notes:** 11w / 13w; 5w / 5w. Conflicting liquid dissociation contrasting vinegar vs slick motor oil spreading.

### FP14f (`smooth_or_slick_cue_vs_flow_and_jamming` | `feeder_rough_cornmeal_vs_smooth_kernels` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Along a trail, Elena pours rough cornmeal into an open narrow feeder.
- **C2:** Along a trail, Elena pours smooth popcorn kernels into an open narrow feeder.
- **T1:** The feeder pours steadily.
- **T2:** The feeder locks inside.
- **Notes:** 12w / 13w; 4w / 4w. Conflicting granular dissociation contrasting rough cornmeal vs smooth popcorn kernels.

### FP14g (`smooth_or_slick_cue_vs_flow_and_jamming` | `tap_apple_juice_vs_slick_cooking_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a picnic table, Jonah opens a tap holding apple juice.
- **C2:** At a picnic table, Jonah opens a tap holding slick cooking oil.
- **T1:** The spout spurts rapidly.
- **T2:** The spout drips sluggishly.
- **Notes:** 11w / 12w; 4w / 4w. Conflicting liquid dissociation contrasting apple juice vs slick cooking oil.

### FP14h (`smooth_or_slick_cue_vs_flow_and_jamming` | `spouts_gritty_salt_vs_smooth_lentils_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Through open slim spouts, the left gets gritty table salt and the right gets smooth dried lentils.
- **C2:** Through open slim spouts, the right gets gritty table salt and the left gets smooth dried lentils.
- **T1:** The left spout clears first.
- **T2:** The right spout clears first.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting gritty table salt vs smooth dried lentils; parent for converse `FP14k`.

### FP14i (`smooth_or_slick_cue_vs_flow_and_jamming` | `funnel_alcohol_vs_slick_motor_oil` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=FP14a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Diego pours rubbing alcohol into an open narrow funnel.
- **C2:** Diego pours slick motor oil into an open narrow funnel.
- **T1:** The funnel clears rapidly.
- **T2:** The funnel drips sluggishly.
- **Notes:** 9w / 10w; 4w / 4w. Matched target-synonym twin of `FP14a` holding contexts fixed.

### FP14j (`smooth_or_slick_cue_vs_flow_and_jamming` | `spout_rough_sand_vs_smooth_beads` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=FP14b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Near a court, Cora pours rough dry sand into an open slim spout.
- **C2:** Near a court, Cora pours smooth plastic beads into an open slim spout.
- **T1:** The load does not wedge inside.
- **T2:** The load does not stream through.
- **Notes:** 13w / 13w; 6w / 6w. Matched negated-target twin of `FP14b` with zero negation words in either context.

### FP14k (`smooth_or_slick_cue_vs_flow_and_jamming` | `spouts_gritty_salt_vs_smooth_lentils_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=FP14h` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Through open slim spouts, the left gets gritty table salt and the right gets smooth dried lentils.
- **C2:** Through open slim spouts, the right gets gritty table salt and the left gets smooth dried lentils.
- **T1:** The right spout stalls tight.
- **T2:** The left spout stalls tight.
- **Notes:** 17w / 17w; 5w / 5w. Matched converse-polarity twin of `FP14h` querying the jammed spout.

### FP14l (`smooth_or_slick_cue_vs_flow_and_jamming` | `tray_broth_vs_slick_cooking_oil` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=FP14c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** On a tilted tray, clear broth splashed near the top.
- **C2:** On a tilted tray, slick cooking oil splashed near the top.
- **T1:** The runoff sped down the tray.
- **T2:** The runoff crawled down the tray.
- **Notes:** 10w / 11w; 6w / 6w. Matched past-tense twin of `FP14c`.

---

### Sub-scenario 4.3: `fine_damp_clumping_vs_dry_pouring` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Breaks the fine-powder-flows-easily shortcut—fine damp powders (`flour`, `baking soda`, `powdered sugar`, `cocoa powder`, `cornstarch`, `chalk dust`, `table salt`, `ground cinnamon`) clump and clog open outlets, whereas coarser dry grains (`dry sand`, `granulated sugar`, `cornmeal`, `coffee grounds`, `dry breadcrumbs`, `sawdust`, `dry rice`) stream freely.*

### FP15a (`fine_damp_clumping_vs_dry_pouring` | `shaker_dry_sand_vs_damp_flour` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Amara shakes coarse dry sand from an open wide shaker.
- **C2:** Amara shakes fine damp flour from an open wide shaker.
- **T1:** The grains sprinkle out steadily.
- **T2:** The clumps clog the holes.
- **Notes:** 10w / 10w; 5w / 5w. Conflicting dissociation contrasting coarse dry sand vs fine damp flour; parent for `FP15i`.

### FP15b (`fine_damp_clumping_vs_dry_pouring` | `funnel_dry_sugar_vs_damp_soda` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Caleb pours coarse granulated sugar down an open wide funnel.
- **C2:** Caleb pours fine damp baking soda down an open wide funnel.
- **T1:** The load rushes through smoothly.
- **T2:** The load packs inside tightly.
- **Notes:** 10w / 11w; 5w / 5w. Conflicting dissociation contrasting coarse granulated sugar vs fine damp baking soda; zero context negation, parent for `FP15j`.

### FP15c (`fine_damp_clumping_vs_dry_pouring` | `scoop_dry_cornmeal_vs_damp_sugar` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a booth, Sylvie tips dry cornmeal from a wide scoop.
- **C2:** At a booth, Sylvie tips fine damp powdered sugar from a wide scoop.
- **T1:** The scoop drops loose grains.
- **T2:** The scoop sticks with clumps.
- **Notes:** 11w / 13w; 5w / 5w. Conflicting dissociation contrasting dry cornmeal vs fine damp powdered sugar; parent for past-tense `FP15k`.

### FP15d (`fine_damp_clumping_vs_dry_pouring` | `sifter_coffee_grounds_vs_damp_cocoa` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In a coffee cart, Devon spoons dry coffee grounds through a sifter.
- **C2:** In a coffee cart, Devon spoons fine damp cocoa powder through a sifter.
- **T1:** The batch slides through freely.
- **T2:** The batch crusts across quickly.
- **Notes:** 12w / 13w; 5w / 5w. Conflicting dissociation contrasting dry coffee grounds vs fine damp cocoa powder.

### FP15e (`fine_damp_clumping_vs_dry_pouring` | `spout_breadcrumbs_vs_damp_cornstarch` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** From an open spout, dry breadcrumbs tip over a bowl.
- **C2:** From an open spout, fine damp cornstarch tips over a bowl.
- **T1:** The spout pours out evenly.
- **T2:** The spout hangs with paste.
- **Notes:** 10w / 11w; 5w / 5w. Conflicting dissociation contrasting dry breadcrumbs vs fine damp cornstarch.

### FP15f (`fine_damp_clumping_vs_dry_pouring` | `nozzle_sawdust_vs_damp_chalk_dust` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a track, a coach shakes dry sawdust through an open wide nozzle.
- **C2:** By a track, a coach shakes fine damp chalk dust through an open wide nozzle.
- **T1:** The load falls in streams.
- **T2:** The load bunches in lumps.
- **Notes:** 13w / 15w; 5w / 5w. Conflicting dissociation contrasting dry sawdust vs fine damp chalk dust.

### FP15g (`fine_damp_clumping_vs_dry_pouring` | `bottle_dry_rice_vs_damp_salt` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, a hiker tips dry rice from an open wide bottle.
- **C2:** At camp, a hiker tips fine damp table salt from an open wide bottle.
- **T1:** The grains tumble out easily.
- **T2:** The clumps cling inside firmly.
- **Notes:** 12w / 14w; 5w / 5w. Conflicting dissociation contrasting dry rice vs fine damp table salt.

### FP15h (`fine_damp_clumping_vs_dry_pouring` | `jars_cornmeal_vs_damp_cinnamon_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Shaken equally, the left jar holds dry cornmeal and the right jar holds fine damp ground cinnamon.
- **C2:** Shaken equally, the right jar holds dry cornmeal and the left jar holds fine damp ground cinnamon.
- **T1:** The left jar empties first.
- **T2:** The right jar empties first.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting dry cornmeal vs fine damp ground cinnamon.

### FP15i (`fine_damp_clumping_vs_dry_pouring` | `shaker_dry_sand_vs_damp_flour` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=FP15a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Amara tips coarse dry sand from an open wide shaker.
- **C2:** Amara tips fine damp flour from an open wide shaker.
- **T1:** The grains sprinkle out steadily.
- **T2:** The clumps clog the holes.
- **Notes:** 10w / 10w; 5w / 5w. Matched synonym-predicate twin of `FP15a` replacing `shakes` with `tips`.

### FP15j (`fine_damp_clumping_vs_dry_pouring` | `funnel_dry_sugar_vs_damp_soda` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=FP15b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Caleb pours coarse granulated sugar down an open wide funnel.
- **C2:** Caleb pours fine damp baking soda down an open wide funnel.
- **T1:** The load does not pack inside.
- **T2:** The load does not rush through.
- **Notes:** 10w / 11w; 6w / 6w. Matched negated-target twin of `FP15b` with zero negation words in either context.

### FP15k (`fine_damp_clumping_vs_dry_pouring` | `scoop_dry_cornmeal_vs_damp_sugar` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=FP15c` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a booth, Sylvie tipped dry cornmeal from a wide scoop.
- **C2:** At a booth, Sylvie tipped fine damp powdered sugar from a wide scoop.
- **T1:** The scoop dropped loose grains.
- **T2:** The scoop stuck with clumps.
- **Notes:** 11w / 13w; 5w / 5w. Matched past-tense twin of `FP15c`.

---

### Sub-scenario 4.4: `vessel_size_vs_viscosity_and_warming` (12 pairs: 8 core + 4 ctrl; Grid `FP16`)
*Plain goal: With spout, valve, or nozzle openings held matched, flow rate follows liquid viscosity and temperature thinning rather than vessel size (`small` cup/can/bottle of runny liquid or warmed viscous fluid vs. `large` jug/drum/vat of viscous or cold fluid).*

### FP16a (`vessel_size_vs_viscosity_and_warming` | `bottle_size_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=FP16b` | `grid=FP16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Through matched spouts, the large left bottle pours water and the small right bottle pours molasses.
- **C2:** Through matched spouts, the large right bottle pours water and the small left bottle pours molasses.
- **T1:** The left bottle flows faster.
- **T2:** The right bottle flows faster.
- **Notes:** 16w / 16w; 5w / 5w. Grid `FP16` aligned cell (`large` aligns with faster flow, `small` with slower), correct entity first; parent for `FP16i`.

### FP16b (`vessel_size_vs_viscosity_and_warming` | `bottle_size_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=FP16a` | `grid=FP16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Through matched spouts, the small left bottle pours warm honey and the large right bottle pours cold honey.
- **C2:** Through matched spouts, the small right bottle pours warm honey and the large left bottle pours cold honey.
- **T1:** The left bottle flows faster.
- **T2:** The right bottle flows faster.
- **Notes:** 18w / 18w; 5w / 5w. Grid `FP16` conflicting cell (`small` conflicts with faster flow, `large` with slower), correct entity first; parent for `FP16j`.

### FP16c (`vessel_size_vs_viscosity_and_warming` | `cup_vs_jug_juice_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Through a matched spout, a small cup pours apple juice.
- **C2:** Through a matched spout, a huge jug pours corn syrup.
- **T1:** The spout gushes briskly.
- **T2:** The spout oozes slowly.
- **Notes:** 10w / 10w; 4w / 4w. Conflicting dissociation contrasting small cup of apple juice vs huge jug of corn syrup; parent for `FP16k`.

### FP16d (`vessel_size_vs_viscosity_and_warming` | `can_vs_drum_warm_vs_cold_oil` | `temperature_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Through a matched valve, a small can drains warm motor oil.
- **C2:** Through a matched valve, a large drum drains cold motor oil.
- **T1:** The valve drains rapidly.
- **T2:** The valve trickles sluggishly.
- **Notes:** 11w / 11w; 4w / 4w. Conflicting dissociation contrasting small can of warm motor oil vs large drum of cold motor oil.

### FP16e (`vessel_size_vs_viscosity_and_warming` | `flask_vs_vat_vinegar_vs_paint` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** From a matched tap, a small flask releases vinegar.
- **C2:** From a matched tap, a large vat releases wet paint.
- **T1:** The tap spurts immediately.
- **T2:** The tap creeps slowly.
- **Notes:** 9w / 10w; 4w / 4w. Conflicting dissociation contrasting small flask of vinegar vs large vat of wet paint.

### FP16f (`vessel_size_vs_viscosity_and_warming` | `pouch_vs_jug_warm_vs_cold_syrup` | `temperature_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Out of a matched nozzle, a small squeeze pouch pours warm maple syrup.
- **C2:** Out of a matched nozzle, a large jug pours cold maple syrup.
- **T1:** The nozzle streams smoothly.
- **T2:** The nozzle drags sluggishly.
- **Notes:** 13w / 12w; 4w / 4w. Conflicting dissociation contrasting small pouch of warm maple syrup vs large jug of cold maple syrup.

### FP16g (`vessel_size_vs_viscosity_and_warming` | `mug_vs_pitcher_tea_vs_molasses` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Tipped through a matched lip, a small mug pours iced tea.
- **C2:** Tipped through a matched lip, a huge pitcher pours molasses.
- **T1:** The pour rushes out fast.
- **T2:** The pour crawls out slowly.
- **Notes:** 11w / 10w; 5w / 5w. Conflicting dissociation contrasting small mug of iced tea vs huge pitcher of molasses.

### FP16h (`vessel_size_vs_viscosity_and_warming` | `jugs_size_warm_vs_cold_molasses_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Through matched spouts, the small left jug pours warm molasses and the large right jug pours cold molasses.
- **C2:** Through matched spouts, the small right jug pours warm molasses and the large left jug pours cold molasses.
- **T1:** The left jug clears faster.
- **T2:** The right jug clears faster.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting small warm vs large cold molasses; parent for converse `FP16l`.

### FP16i (`vessel_size_vs_viscosity_and_warming` | `bottle_size_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=FP16a` | `grid=FP16` | `row_factor=aligned` | `column_factor=correct_second` | `supplement=grid_mention_order` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Through matched spouts, the small right bottle pours molasses and the large left bottle pours water.
- **C2:** Through matched spouts, the small left bottle pours molasses and the large right bottle pours water.
- **T1:** The left bottle flows faster.
- **T2:** The right bottle flows faster.
- **Notes:** 16w / 16w; 5w / 5w. Grid `FP16` aligned cell, correct entity second.

### FP16j (`vessel_size_vs_viscosity_and_warming` | `bottle_size_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=FP16b` | `grid=FP16` | `row_factor=conflicting` | `column_factor=correct_second` | `supplement=grid_mention_order` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Through matched spouts, the large right bottle pours cold honey and the small left bottle pours warm honey.
- **C2:** Through matched spouts, the large left bottle pours cold honey and the small right bottle pours warm honey.
- **T1:** The left bottle flows faster.
- **T2:** The right bottle flows faster.
- **Notes:** 18w / 18w; 5w / 5w. Grid `FP16` conflicting cell, correct entity second.

### FP16k (`vessel_size_vs_viscosity_and_warming` | `cup_vs_jug_juice_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=FP16c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Through a matched spout, a small cup pours apple juice.
- **C2:** Through a matched spout, a huge jug pours corn syrup.
- **T1:** The spout shoots briskly.
- **T2:** The spout creeps slowly.
- **Notes:** 10w / 10w; 4w / 4w. Matched target-synonym twin of `FP16c` holding contexts fixed.

### FP16l (`vessel_size_vs_viscosity_and_warming` | `jugs_size_warm_vs_cold_molasses_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=FP16h` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Through matched spouts, the small left jug pours warm molasses and the large right jug pours cold molasses.
- **C2:** Through matched spouts, the small right jug pours warm molasses and the large left jug pours cold molasses.
- **T1:** The right jug lags behind.
- **T2:** The left jug lags behind.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `FP16h` querying the slower jug.
