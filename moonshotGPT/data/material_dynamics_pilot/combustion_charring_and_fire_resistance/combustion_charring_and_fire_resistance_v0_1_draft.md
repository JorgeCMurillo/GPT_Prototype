# Combustion, charring, and fire resistance family draft — v0.1 (182 pairs: 128 core + 54 matched controls)

Design draft for `combustion_charring_and_fire_resistance`, Family 5 of 5 planned families in `material_dynamics_pilot` (`flow_pouring_and_clogging`, `mixing_dissolving_and_settling`, `thermal_conduction_and_heat_response`, `drying_curing_and_environmental_aging`, `combustion_charring_and_fire_resistance`).

- **Weighting:** `domain (material_dynamics) -> family (combustion_charring_and_fire_resistance) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **ignition of flammable vs. fireproof solids across diverse ignition sources (flames, grinder/welding/flint sparks, focused sunlight, glowing heater/toaster coils, hot exhaust pipes), kindling fineness and burning to ash**, **combustible vs. nonflammable liquids and gases**, **oxygen supply, smothering, airflow venting, and moisture effects on fire**, and **combustion cue dissociations** across everyday materials from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No generic heating/cooling already in `physical_interactions_pilot/thermal_interactions`:** Test true ignition, charring, flaming, burning to ash, and extinguishing/smothering behavior rather than non-burning warming or cooling.
- **Scene minimalism & length caps:** Default to **1 material/object + 1 heat/ignition source or environment** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"`, `"alike"`, or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `flammable_vs_fireproof_solids` | `direct_flame_flammable_vs_fireproof_solids`, `sparks_focused_sun_and_radiant_heat_ignition`, `kindling_fineness_and_ash_consumption`, `reverse_solid_combustion_diagnosis` | Drafted | `CF01a–CF04k` | 45 (32 core + 13 ctrl) |
| `combustible_vs_nonflammable_fluids_and_gases` | `volatile_flammable_liquids_vs_nonflammable_liquids`, `fuel_gases_vs_inert_nonflammable_gases`, `wick_and_hot_pan_oil_burning_vs_nonburning_liquids`, `reverse_fluid_and_gas_combustion_diagnosis` | Drafted | `CF05a–CF08k` | 45 (32 core + 13 ctrl) |
| `oxygen_supply_smothering_and_moisture_effects` | `smothering_and_oxygen_cutoff`, `airflow_venting_and_ember_glow`, `moisture_and_wet_vs_dry_ignition`, `reverse_oxygen_and_moisture_diagnosis` | Drafted | `CF09a–CF12k` | 45 (32 core + 13 ctrl) |
| `combustion_and_fire_dissociation` | `thickness_vs_solid_flammability`, `clarity_and_color_vs_liquid_flammability`, `fuel_amount_vs_oxygen_and_moisture`, `weight_and_bulk_vs_fire_resistance` | Drafted | `CF13a–CF16l` | 47 (32 core + 15 ctrl; 2 grids) |
| **Total** | **16 of 16 sub-scenarios drafted** | **Complete (Skill 4/4)** | **`CF01a–CF16l`** | **182 (128 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (54 matched pairs: 52 base + 2 grid supplement)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (10: 8 base + 2 `supplement=grid`):** `CF01h↔CF01i`, `CF04h↔CF04i`, `CF05h↔CF05i`, `CF08h↔CF08i`, `CF09h↔CF09i`, `CF12h↔CF12i`, `CF13a↔CF13i`, `CF13b↔CF13j`, `CF16a↔CF16i` (`supplement=grid`), `CF16b↔CF16j` (`supplement=grid`)
- **`context_voice=passive` (4):** `CF01a↔CF01j`, `CF05a↔CF05j`, `CF09a↔CF09j`, `CF13c↔CF13k`
- **`synonym_predicate` (8):** `CF02a↔CF02i`, `CF03a↔CF03i`, `CF06a↔CF06i`, `CF07a↔CF07i`, `CF10a↔CF10i`, `CF11a↔CF11i`, `CF13d↔CF13l`, `CF15a↔CF15i`
- **`target_synonym` (8):** `CF01b↔CF01k`, `CF04a↔CF04j`, `CF05b↔CF05k`, `CF08a↔CF08j`, `CF09b↔CF09k`, `CF12a↔CF12j`, `CF14a↔CF14i`, `CF16c↔CF16k`
- **`target_form=negated` (8, zero context negation):** `CF02b↔CF02j`, `CF03b↔CF03j`, `CF06b↔CF06j`, `CF07b↔CF07j`, `CF10b↔CF10j`, `CF11b↔CF11j`, `CF14b↔CF14j`, `CF15b↔CF15j`
- **`target_polarity=converse` (8):** `CF02h↔CF02k`, `CF03h↔CF03l`, `CF06h↔CF06k`, `CF07h↔CF07l`, `CF10h↔CF10k`, `CF11h↔CF11l`, `CF14h↔CF14k`, `CF16h↔CF16l`
- **`tense=past` (8):** `CF03c↔CF03k`, `CF04b↔CF04k`, `CF07c↔CF07k`, `CF08b↔CF08k`, `CF11c↔CF11k`, `CF12b↔CF12k`, `CF14c↔CF14l`, `CF15c↔CF15k`

---

## Skill 1: `flammable_vs_fireproof_solids` (`CF01a–CF04k`, 4 sub-scenarios, 45 pairs: 32 core + 13 ctrl)

*Plain definition: Tests solid combustion across multiple ignition mechanisms—direct flames (`match`, `coals`, `torch`, `lighter`, `gas burner`, `candle`, `fireplace`), non-flame ignition (`grinder sparks`, `welding sparks`, `flint sparks`, `focused sunlight`, `toaster coil`, `heater coil`, `hot exhaust pipe`), kindling fineness and burning away to ash, and reverse solid-combustion diagnosis.*

### Sub-scenario 1.1: `direct_flame_flammable_vs_fireproof_solids` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Touched by a match, torch, lighter, gas burner, candle, fireplace flame, or glowing coals, dry paper, wood, burlap, cardboard, cotton, bamboo, and linen catch fire or char, while aluminum foil, brick, stainless steel, porcelain, cast iron, marble, quartz, and fiberglass stay unburned.*

### CF01a (`direct_flame_flammable_vs_fireproof_solids` | `match_paper_vs_aluminum_foil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya touches a lit match to a dry strip of paper.
- **C2:** Maya touches a lit match to a strip of aluminum foil.
- **T1:** The strip catches fire quickly.
- **T2:** The strip stays unburned.
- **Notes:** 11w / 11w; 5w / 4w. Lit-match contrast between dry paper vs aluminum foil; parent for passive `CF01j`.

### CF01b (`direct_flame_flammable_vs_fireproof_solids` | `coals_pine_wood_vs_brick` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen lays a dry block of pine wood onto glowing coals.
- **C2:** Owen lays a block of brick onto glowing coals.
- **T1:** The block burns steadily.
- **T2:** The block remains intact.
- **Notes:** 11w / 9w; 4w / 4w. Glowing-coals contrast between dry pine wood vs brick; parent for `CF01k`.

### CF01c (`direct_flame_flammable_vs_fireproof_solids` | `torch_plywood_vs_stainless_steel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A welder aims a lit torch at a plywood panel.
- **C2:** A welder aims a lit torch at a stainless steel panel.
- **T1:** The panel chars black.
- **T2:** The panel holds solid.
- **Notes:** 10w / 11w; 4w / 4w. Torch contrast between plywood vs stainless steel panel.

### CF01d (`direct_flame_flammable_vs_fireproof_solids` | `lighter_burlap_vs_porcelain` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mia holds a lit lighter under a burlap coaster.
- **C2:** Mia holds a lit lighter under a porcelain coaster.
- **T1:** The coaster flares up.
- **T2:** The coaster sits unharmed.
- **Notes:** 9w / 9w; 4w / 4w. Lighter contrast between burlap vs porcelain coaster.

### CF01e (`direct_flame_flammable_vs_fireproof_solids` | `burner_cardboard_vs_cast_iron` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Omar sets a cardboard lid onto a lit gas burner.
- **C2:** Omar sets a cast iron lid onto a lit gas burner.
- **T1:** The lid smokes and flames.
- **T2:** The lid endures unburned.
- **Notes:** 10w / 11w; 5w / 4w. Gas-burner contrast between cardboard vs cast iron lid.

### CF01f (`direct_flame_flammable_vs_fireproof_solids` | `candle_cotton_cloth_vs_marble` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora holds a burning candle against a cotton cloth trivet.
- **C2:** Nora holds a burning candle against a marble trivet.
- **T1:** The trivet ignites fast.
- **T2:** The trivet resists fire.
- **Notes:** 10w / 9w; 4w / 4w. Candle contrast between cotton cloth vs marble trivet.

### CF01g (`direct_flame_flammable_vs_fireproof_solids` | `fireplace_bamboo_vs_quartz` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Eli sets a dry bamboo rod into a crackling fireplace.
- **C2:** Eli sets a quartz rod into a crackling fireplace.
- **T1:** The rod turns to embers.
- **T2:** The rod keeps solid form.
- **Notes:** 10w / 9w; 5w / 5w. Fireplace contrast between dry bamboo vs quartz rod.

### CF01h (`direct_flame_flammable_vs_fireproof_solids` | `candle_linen_vs_fiberglass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Held equally over a burning candle, the left cloth is linen and the right cloth is fiberglass.
- **C2:** Held equally over a burning candle, the left cloth is fiberglass and the right cloth is linen.
- **T1:** The left cloth blazes.
- **T2:** The right cloth blazes.
- **Notes:** 17w / 17w; 4w / 4w. Exact word-bag object swap contrasting linen vs fiberglass cloth; parent for `CF01i`.

### CF01i (`direct_flame_flammable_vs_fireproof_solids` | `candle_linen_vs_fiberglass_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CF01h` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Held equally over a burning candle, the right cloth is fiberglass and the left cloth is linen.
- **C2:** Held equally over a burning candle, the right cloth is linen and the left cloth is fiberglass.
- **T1:** The left cloth blazes.
- **T2:** The right cloth blazes.
- **Notes:** 17w / 17w; 4w / 4w. Strict mention-order twin of `CF01h`, preserving every word while naming fiberglass first.

### CF01j (`direct_flame_flammable_vs_fireproof_solids` | `match_paper_vs_aluminum_foil` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CF01a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A dry strip of paper is touched with a lit match by Maya.
- **C2:** A strip of aluminum foil is touched with a lit match by Maya.
- **T1:** The strip catches fire quickly.
- **T2:** The strip stays unburned.
- **Notes:** 13w / 13w; 5w / 4w. Matched passive-voice twin of `CF01a`.

### CF01k (`direct_flame_flammable_vs_fireproof_solids` | `coals_pine_wood_vs_brick` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CF01b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen lays a dry block of pine wood onto glowing coals.
- **C2:** Owen lays a block of brick onto glowing coals.
- **T1:** The block catches steady flame.
- **T2:** The block stays whole.
- **Notes:** 11w / 9w; 5w / 4w. Matched target-synonym twin of `CF01b` holding contexts fixed.

---

### Sub-scenario 1.2: `sparks_focused_sun_and_radiant_heat_ignition` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Non-flame ignition sources—grinder sparks, welding sparks, flint strikes, focused sunlight through a lens, glowing toaster and heater coils, and hot exhaust pipes—ignite or char dry combustibles (`sawdust`, `paper`, `cotton ball`, `paper towel`, `straw`, `linen`, `cardboard`, `cork`), while leaving `concrete`, `slate`, `gravel`, `aluminum foil`, `brick`, `ceramic`, `steel`, and `marble` unburned.*

### CF02a (`sparks_focused_sun_and_radiant_heat_ignition` | `sparks_sawdust_vs_concrete` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A grinder throws hot sparks onto dry sawdust on the floor.
- **C2:** A grinder throws hot sparks onto dry concrete on the floor.
- **T1:** The spot catches fire.
- **T2:** The spot stays unburned.
- **Notes:** 11w / 11w; 4w / 4w. Grinder-sparks contrast between dry sawdust vs dry concrete; parent for `CF02i`.

### CF02b (`sparks_focused_sun_and_radiant_heat_ignition` | `lens_paper_vs_slate` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Maya focuses bright sunlight through a lens onto a dry paper square.
- **C2:** Maya focuses bright sunlight through a lens onto a slate square.
- **T1:** The square smokes and ignites.
- **T2:** The square remains unburned.
- **Notes:** 12w / 11w; 5w / 4w. Focused-sunlight contrast between dry paper vs slate square; zero context negation, parent for `CF02j`.

### CF02c (`sparks_focused_sun_and_radiant_heat_ignition` | `flint_cotton_ball_vs_gravel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo strikes flint sparks onto a dry cotton ball by camp.
- **C2:** Leo strikes flint sparks onto dry gravel by camp.
- **T1:** The pile flares up.
- **T2:** The pile sits untouched.
- **Notes:** 11w / 9w; 4w / 4w. Flint-spark contrast between dry cotton ball vs dry gravel.

### CF02d (`sparks_focused_sun_and_radiant_heat_ignition` | `toaster_coil_towel_vs_foil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Kate drops a dry paper towel scrap onto a glowing toaster coil.
- **C2:** Kate drops an aluminum foil scrap onto a glowing toaster coil.
- **T1:** The scrap chars black.
- **T2:** The scrap holds intact.
- **Notes:** 12w / 11w; 4w / 4w. Toaster-coil contrast between dry paper towel vs aluminum foil scrap.

### CF02e (`sparks_focused_sun_and_radiant_heat_ignition` | `exhaust_straw_vs_brick` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A bundle of dry straw rests against a hot exhaust pipe.
- **C2:** A chunk of brick rests against a hot exhaust pipe.
- **T1:** The load smolders and burns.
- **T2:** The load endures intact.
- **Notes:** 11w / 10w; 5w / 4w. Hot-exhaust-pipe contrast between dry straw vs brick.

### CF02f (`sparks_focused_sun_and_radiant_heat_ignition` | `heater_coil_linen_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A dry linen mat rests against a glowing heater coil.
- **C2:** A ceramic mat rests against a glowing heater coil.
- **T1:** The mat scorches quickly.
- **T2:** The mat resists heat.
- **Notes:** 10w / 9w; 4w / 4w. Heater-coil contrast between dry linen vs ceramic mat.

### CF02g (`sparks_focused_sun_and_radiant_heat_ignition` | `welding_cardboard_vs_steel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Welding sparks shower onto a dry cardboard sheet on a bench.
- **C2:** Welding sparks shower onto a steel sheet on a bench.
- **T1:** The sheet turns to flame.
- **T2:** The sheet keeps clean.
- **Notes:** 11w / 10w; 5w / 4w. Welding-sparks contrast between dry cardboard vs steel sheet.

### CF02h (`sparks_focused_sun_and_radiant_heat_ignition` | `sunbeam_cork_vs_marble_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Under a focused sunbeam, the left coaster is dry cork and the right coaster is marble.
- **C2:** Under a focused sunbeam, the left coaster is marble and the right coaster is dry cork.
- **T1:** The left coaster blackens.
- **T2:** The right coaster blackens.
- **Notes:** 16w / 16w; 4w / 4w. Exact word-bag object swap contrasting dry cork vs marble under focused sun; parent for converse `CF02k`.

### CF02i (`sparks_focused_sun_and_radiant_heat_ignition` | `sparks_sawdust_vs_concrete` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CF02a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A grinder sends hot sparks onto dry sawdust on the floor.
- **C2:** A grinder sends hot sparks onto dry concrete on the floor.
- **T1:** The spot catches fire.
- **T2:** The spot stays unburned.
- **Notes:** 11w / 11w; 4w / 4w. Matched synonym-predicate twin of `CF02a` replacing `throws` with `sends`.

### CF02j (`sparks_focused_sun_and_radiant_heat_ignition` | `lens_paper_vs_slate` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CF02b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Maya focuses bright sunlight through a lens onto a dry paper square.
- **C2:** Maya focuses bright sunlight through a lens onto a slate square.
- **T1:** The square does not stay unburned.
- **T2:** The square does not catch flame.
- **Notes:** 12w / 11w; 6w / 6w. Matched negated-target twin of `CF02b` with zero negation words in either context.

### CF02k (`sparks_focused_sun_and_radiant_heat_ignition` | `sunbeam_cork_vs_marble_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CF02h` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Under a focused sunbeam, the left coaster is dry cork and the right coaster is marble.
- **C2:** Under a focused sunbeam, the left coaster is marble and the right coaster is dry cork.
- **T1:** The right coaster stays clean.
- **T2:** The left coaster stays clean.
- **Notes:** 16w / 16w; 5w / 5w. Matched converse-polarity twin of `CF02h` querying the unburned marble coaster.

---

### Sub-scenario 1.3: `kindling_fineness_and_ash_consumption` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Holding fuel material fixed, thin dry shavings, shredded strips, splinters, and loose straw ignite rapidly from one brief match, flint spark, or focused sunbeam whereas thick solid logs or packed blocks only scorch slightly; over sustained burning in coals or a stove, organic fuels burn down to ash while fireproof solids hold solid mass.*

### CF03a (`kindling_fineness_and_ash_consumption` | `match_pine_shavings_vs_log` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo holds a single lit match under dry pine wood shavings.
- **C2:** Leo holds a single lit match under a thick pine wood log.
- **T1:** The wood catches flame fast.
- **T2:** The wood only scorches slightly.
- **Notes:** 11w / 12w; 5w / 5w. Kindling-fineness contrast between pine wood shavings vs thick log; parent for `CF03i`.

### CF03b (`kindling_fineness_and_ash_consumption` | `sunbeam_shredded_vs_block_paper` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora aims a focused sunbeam at loose shredded paper.
- **C2:** Nora aims a focused sunbeam at a thick solid paper block.
- **T1:** The paper ignites quickly.
- **T2:** The paper stays unlit.
- **Notes:** 9w / 11w; 4w / 4w. Focused-sunbeam contrast between loose shredded paper vs thick solid paper block; zero context negation, parent for `CF03j`.

### CF03c (`kindling_fineness_and_ash_consumption` | `flint_oak_splinters_vs_beam` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker strikes flint sparks onto thin oak wood splinters.
- **C2:** A worker strikes flint sparks onto a thick oak wood beam.
- **T1:** The wood flares bright.
- **T2:** The wood remains unlit.
- **Notes:** 10w / 11w; 4w / 4w. Flint-spark contrast between thin oak wood splinters vs thick beam; parent for past-tense `CF03k`.

### CF03d (`kindling_fineness_and_ash_consumption` | `lighter_loose_straw_vs_charcoal_block` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Jude briefly holds a lit lighter to loose dry straw.
- **C2:** Jude briefly holds a lit lighter to a dense charcoal block.
- **T1:** The fuel blazes immediately.
- **T2:** The fuel sits unlit.
- **Notes:** 10w / 11w; 4w / 4w. Brief-lighter contrast between loose dry straw vs dense charcoal block.

### CF03e (`kindling_fineness_and_ash_consumption` | `firepit_oak_wood_vs_granite_ash` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** An oak wood block sits inside hot firepit coals all evening.
- **C2:** A granite block sits inside hot firepit coals all evening.
- **T1:** The block crumbles into ash.
- **T2:** The block keeps solid weight.
- **Notes:** 11w / 10w; 5w / 5w. Firepit ash-consumption contrast between oak wood vs granite block.

### CF03f (`kindling_fineness_and_ash_consumption` | `fireplace_cardboard_vs_terracotta_ash` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A dry cardboard tray rests in a blazing fireplace for minutes.
- **C2:** A terracotta tray rests in a blazing fireplace for minutes.
- **T1:** The tray burns away to ash.
- **T2:** The tray holds full mass.
- **Notes:** 11w / 10w; 6w / 5w. Fireplace ash-consumption contrast between cardboard vs terracotta tray.

### CF03g (`kindling_fineness_and_ash_consumption` | `stove_cork_vs_titanium_ash` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Ben leaves a dry cork disc inside a roaring stove until dark.
- **C2:** Ben leaves a titanium disc inside a roaring stove until dark.
- **T1:** The disc vanishes into smoke.
- **T2:** The disc endures solid.
- **Notes:** 12w / 11w; 5w / 4w. Roaring-stove contrast between dry cork vs titanium disc.

### CF03h (`kindling_fineness_and_ash_consumption` | `paper_shredded_vs_solid_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Touched by one match, the left stack is shredded paper and the right stack is solid thick paper.
- **C2:** Touched by one match, the left stack is solid thick paper and the right stack is shredded paper.
- **T1:** The left stack kindles.
- **T2:** The right stack kindles.
- **Notes:** 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting shredded vs solid thick paper; parent for converse `CF03l`.

### CF03i (`kindling_fineness_and_ash_consumption` | `match_pine_shavings_vs_log` | `form_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CF03a` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo sets a single lit match under dry pine wood shavings.
- **C2:** Leo sets a single lit match under a thick pine wood log.
- **T1:** The wood catches flame fast.
- **T2:** The wood only scorches slightly.
- **Notes:** 11w / 12w; 5w / 5w. Matched synonym-predicate twin of `CF03a` replacing `holds` with `sets`.

### CF03j (`kindling_fineness_and_ash_consumption` | `sunbeam_shredded_vs_block_paper` | `form_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CF03b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora aims a focused sunbeam at loose shredded paper.
- **C2:** Nora aims a focused sunbeam at a thick solid paper block.
- **T1:** The paper does not stay unlit.
- **T2:** The paper does not catch fire.
- **Notes:** 9w / 11w; 6w / 6w. Matched negated-target twin of `CF03b` with zero negation words in either context.

### CF03k (`kindling_fineness_and_ash_consumption` | `flint_oak_splinters_vs_beam` | `form_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CF03c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker struck flint sparks onto thin oak wood splinters.
- **C2:** A worker struck flint sparks onto a thick oak wood beam.
- **T1:** The wood flared bright.
- **T2:** The wood remained unlit.
- **Notes:** 10w / 11w; 4w / 4w. Matched past-tense twin of `CF03c`.

### CF03l (`kindling_fineness_and_ash_consumption` | `paper_shredded_vs_solid_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CF03h` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Touched by one match, the left stack is shredded paper and the right stack is solid thick paper.
- **C2:** Touched by one match, the left stack is solid thick paper and the right stack is shredded paper.
- **T1:** The right stack stays unlit.
- **T2:** The left stack stays unlit.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `CF03h` querying the unlit thick paper.

---

### Sub-scenario 1.4: `reverse_solid_combustion_diagnosis` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Observing whether a solid burns to ash, catches fire from grinder or flint sparks, chars under a focused lens, or ignites rapidly from one match diagnoses either the hidden solid (`oak wood` vs `granite`, `sawdust` vs `concrete`, `paper` vs `slate`, `linen` vs `fiberglass`, `straw` vs `brick`, `burlap`), fireproof property, or kindling fineness (shavings vs timber).*

### CF04a (`reverse_solid_combustion_diagnosis` | `coals_wood_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Resting in hot firepit coals for an hour, a block burns down to gray ash.
- **C2:** Resting in hot firepit coals for an hour, a block stays solid and intact.
- **T1:** The block consists of oak wood.
- **T2:** The block consists of granite.
- **Notes:** 15w / 14w; 6w / 5w. Reverse firepit-ash diagnosis contrasting oak wood vs granite; parent for `CF04j`.

### CF04b (`reverse_solid_combustion_diagnosis` | `match_shavings_vs_timber_reverse` | `outcome_swap__form_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Touched by one match, dry pine wood lights up right away.
- **C2:** Touched by one match, dry pine wood only scorches at one spot.
- **T1:** The match touches thin shavings.
- **T2:** The match touches thick timber.
- **Notes:** 11w / 12w; 5w / 5w. Reverse kindling-fineness diagnosis contrasting thin shavings vs thick timber; parent for past-tense `CF04k`.

### CF04c (`reverse_solid_combustion_diagnosis` | `sparks_sawdust_vs_concrete_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Hit by hot grinder sparks, dry material on the shop floor bursts into fire.
- **C2:** Hit by hot grinder sparks, dry material on the shop floor stays unburned.
- **T1:** The floor holds dry sawdust.
- **T2:** The floor holds concrete.
- **Notes:** 14w / 13w; 5w / 4w. Reverse grinder-sparks diagnosis contrasting dry sawdust vs concrete.

### CF04d (`reverse_solid_combustion_diagnosis` | `lens_paper_vs_slate_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Under sunlight focused through a lens, a flat square smokes and chars.
- **C2:** Under sunlight focused through a lens, a flat square stays cool and unburned.
- **T1:** The square uses dry paper.
- **T2:** The square uses slate.
- **Notes:** 12w / 13w; 5w / 4w. Reverse focused-lens diagnosis contrasting dry paper vs slate.

### CF04e (`reverse_solid_combustion_diagnosis` | `coil_linen_vs_fiberglass_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Touching a glowing heater coil, a thin woven cloth catches fire quickly.
- **C2:** Touching a glowing heater coil, a thin woven cloth stays unburned intact.
- **T1:** The coil meets dry linen.
- **T2:** The coil meets fiberglass.
- **Notes:** 12w / 12w; 5w / 4w. Reverse heater-coil diagnosis contrasting dry linen vs fiberglass.

### CF04f (`reverse_solid_combustion_diagnosis` | `flint_flammable_vs_fireproof_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Hit by a flint spark, a dry sample bursts into fire.
- **C2:** Hit by a flint spark, a dry sample remains completely unburned.
- **T1:** The solid ignites easily.
- **T2:** The solid resists fire.
- **Notes:** 11w / 11w; 4w / 4w. Reverse flint-spark flammability property diagnosis for an anonymous solid.

### CF04g (`reverse_solid_combustion_diagnosis` | `exhaust_straw_vs_brick_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Pressed against a hot exhaust pipe, dry material smolders and smokes.
- **C2:** Pressed against a hot exhaust pipe, dry material stays solid and unharmed.
- **T1:** The pipe contacts dry straw.
- **T2:** The pipe contacts brick.
- **Notes:** 11w / 12w; 5w / 4w. Reverse hot-exhaust diagnosis contrasting dry straw vs brick.

### CF04h (`reverse_solid_combustion_diagnosis` | `candle_burlap_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Held equally over a burning candle, the left mat catches fire and the right mat stays unburned.
- **C2:** Held equally over a burning candle, the left mat stays unburned and the right mat catches fire.
- **T1:** The left mat is burlap.
- **T2:** The right mat is burlap.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag object swap diagnosing which mat is burlap; parent for `CF04i`.

### CF04i (`reverse_solid_combustion_diagnosis` | `candle_burlap_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=CF04h` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Held equally over a burning candle, the right mat stays unburned and the left mat catches fire.
- **C2:** Held equally over a burning candle, the right mat catches fire and the left mat stays unburned.
- **T1:** The left mat is burlap.
- **T2:** The right mat is burlap.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `CF04h`, preserving every word while naming the unburned mat first.

### CF04j (`reverse_solid_combustion_diagnosis` | `coals_wood_vs_granite_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CF04a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Resting in hot firepit coals for an hour, a block burns down to gray ash.
- **C2:** Resting in hot firepit coals for an hour, a block stays solid and intact.
- **T1:** The block is made of oak wood.
- **T2:** The block is made of granite.
- **Notes:** 15w / 14w; 7w / 6w. Matched target-synonym twin of `CF04a` holding contexts fixed.

### CF04k (`reverse_solid_combustion_diagnosis` | `match_shavings_vs_timber_reverse` | `outcome_swap__form_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CF04b` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Touched by one match, dry pine wood lit up right away.
- **C2:** Touched by one match, dry pine wood only scorched at one spot.
- **T1:** The match touched thin shavings.
- **T2:** The match touched thick timber.
- **Notes:** 11w / 12w; 5w / 5w. Matched past-tense twin of `CF04b`.

---

## Skill 2: `combustible_vs_nonflammable_fluids_and_gases` (`CF05a–CF08k`, 4 sub-scenarios, 45 pairs: 32 core + 13 ctrl)

*Plain definition: Tests liquid and gas flammability across open sparks, strikers, lit matches, stove pilots, lantern wicks, and overheated skillets—contrasting volatile flammable liquids (`rubbing alcohol`, `lighter fluid`, `turpentine`, `gasoline`, `paint thinner`, `camping fuel`, `ethanol`, `acetone`), fuel gases (`propane`, `natural gas`, `butane`), and wick/pan oils (`lamp oil`, `cooking oil`, `kerosene`, `peanut oil`, `candle wax`, `olive oil`, `sesame oil`, `diesel`) against aqueous nonflammable liquids (`water`, `apple juice`, `milk`, `muddy water`, `honey`, `iced tea`, `corn syrup`, `vinegar`, `clear broth`, `tomato juice`, `orange juice`, `black coffee`, `maple syrup`) and inert gases (`nitrogen`, `helium`, `carbon dioxide`, `water vapor`), plus reverse diagnosis.*

### Sub-scenario 2.1: `volatile_flammable_liquids_vs_nonflammable_liquids` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Touched by a spark, match, or striker at room temperature, volatile flammable liquids (`rubbing alcohol`, `lighter fluid`, `turpentine`, `gasoline`, `paint thinner`, `camping fuel`, `ethanol`, `acetone`) ignite readily, whereas aqueous liquids (`water`, `apple juice`, `milk`, `muddy water`, `honey`, `iced tea`, `corn syrup`, `vinegar`) do not burn and extinguish the spark.*

### CF05a (`volatile_flammable_liquids_vs_nonflammable_liquids` | `dish_alcohol_vs_water_spark` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A spark lands inside an open dish of rubbing alcohol.
- **C2:** A spark lands inside an open dish of water.
- **T1:** The dish bursts into fire.
- **T2:** The dish snuffs the spark.
- **Notes:** 10w / 9w; 5w / 5w. Bench-spark contrast between rubbing alcohol vs water; parent for passive `CF05j`.

### CF05b (`volatile_flammable_liquids_vs_nonflammable_liquids` | `bowl_lighter_fluid_vs_juice_match` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen drops a lit match into a shallow bowl of lighter fluid.
- **C2:** Owen drops a lit match into a shallow bowl of apple juice.
- **T1:** The bowl flares up fast.
- **T2:** The bowl douses the match.
- **Notes:** 12w / 12w; 5w / 5w. Match-ignition contrast between lighter fluid vs apple juice; parent for `CF05k`.

### CF05c (`volatile_flammable_liquids_vs_nonflammable_liquids` | `cup_turpentine_vs_milk_striker` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora brings a striker spark near a shallow cup of turpentine.
- **C2:** Nora brings a striker spark near a shallow cup of milk.
- **T1:** The cup catches fire quickly.
- **T2:** The cup stays dark.
- **Notes:** 11w / 11w; 5w / 4w. Striker-spark contrast between turpentine vs milk.

### CF05d (`volatile_flammable_liquids_vs_nonflammable_liquids` | `spill_gasoline_vs_muddy_water` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A mechanic drops a hot spark onto a spill of gasoline.
- **C2:** A mechanic drops a hot spark onto a spill of muddy water.
- **T1:** The spill flashes bright.
- **T2:** The spill remains unlit.
- **Notes:** 11w / 12w; 4w / 4w. Hot-spark spill contrast between gasoline vs muddy water.

### CF05e (`volatile_flammable_liquids_vs_nonflammable_liquids` | `tray_thinner_vs_honey_spark` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A painter drops a spark onto a tray of paint thinner.
- **C2:** A painter drops a spark onto a tray of honey.
- **T1:** The tray blazes immediately.
- **T2:** The tray sits unburned.
- **Notes:** 11w / 10w; 4w / 4w. Spark-tray contrast between paint thinner vs honey.

### CF05f (`volatile_flammable_liquids_vs_nonflammable_liquids` | `tin_camping_fuel_vs_iced_tea` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Leo clicks a camp striker over a tin of camping fuel.
- **C2:** Leo clicks a camp striker over a tin of iced tea.
- **T1:** The tin lights right away.
- **T2:** The tin keeps dark.
- **Notes:** 11w / 11w; 5w / 4w. Camp-striker contrast between camping fuel vs iced tea.

### CF05g (`volatile_flammable_liquids_vs_nonflammable_liquids` | `puddle_ethanol_vs_corn_syrup` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A spark falls onto a puddle of ethanol on a counter.
- **C2:** A spark falls onto a puddle of corn syrup on a counter.
- **T1:** The puddle burns steadily.
- **T2:** The puddle resists the spark.
- **Notes:** 11w / 12w; 4w / 5w. Counter-spill spark contrast between ethanol vs corn syrup.

### CF05h (`volatile_flammable_liquids_vs_nonflammable_liquids` | `dishes_acetone_vs_vinegar_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Touched equally by a spark, the left dish holds acetone and the right dish holds vinegar.
- **C2:** Touched equally by a spark, the left dish holds vinegar and the right dish holds acetone.
- **T1:** The left dish ignites.
- **T2:** The right dish ignites.
- **Notes:** 16w / 16w; 4w / 4w. Exact word-bag object swap contrasting acetone vs vinegar; parent for `CF05i`.

### CF05i (`volatile_flammable_liquids_vs_nonflammable_liquids` | `dishes_acetone_vs_vinegar_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CF05h` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Touched equally by a spark, the right dish holds vinegar and the left dish holds acetone.
- **C2:** Touched equally by a spark, the right dish holds acetone and the left dish holds vinegar.
- **T1:** The left dish ignites.
- **T2:** The right dish ignites.
- **Notes:** 16w / 16w; 4w / 4w. Strict mention-order twin of `CF05h`, preserving every word while naming vinegar first.

### CF05j (`volatile_flammable_liquids_vs_nonflammable_liquids` | `dish_alcohol_vs_water_spark` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CF05a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** An open dish of rubbing alcohol is struck inside by a spark.
- **C2:** An open dish of water is struck inside by a spark.
- **T1:** The dish bursts into fire.
- **T2:** The dish snuffs the spark.
- **Notes:** 12w / 11w; 5w / 5w. Matched passive-voice twin of `CF05a`.

### CF05k (`volatile_flammable_liquids_vs_nonflammable_liquids` | `bowl_lighter_fluid_vs_juice_match` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CF05b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen drops a lit match into a shallow bowl of lighter fluid.
- **C2:** Owen drops a lit match into a shallow bowl of apple juice.
- **T1:** The bowl catches fire fast.
- **T2:** The bowl snuffs the match.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym twin of `CF05b` holding contexts fixed.

---

### Sub-scenario 2.2: `fuel_gases_vs_inert_nonflammable_gases` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Released into air past a stove igniter, spark, pilot, or striker, combustible fuel gases (`propane`, `natural gas`, `butane`) ignite quickly, whereas nonflammable inert gases (`nitrogen`, `helium`, `carbon dioxide`, `water vapor`) stay dark and unlit.*

### CF06a (`fuel_gases_vs_inert_nonflammable_gases` | `valve_propane_vs_nitrogen` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya opens a camp stove valve releasing propane past a clicking igniter.
- **C2:** Maya opens a camp stove valve releasing nitrogen past a clicking igniter.
- **T1:** The burner lights right away.
- **T2:** The burner stays unlit.
- **Notes:** 12w / 12w; 5w / 4w. Camp-stove igniter contrast between propane vs nitrogen; parent for `CF06i`.

### CF06b (`fuel_gases_vs_inert_nonflammable_gases` | `tube_natural_gas_vs_helium` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A spark clicks inside a glass tube holding natural gas and air.
- **C2:** A spark clicks inside a glass tube holding helium and air.
- **T1:** The gas flashes bright.
- **T2:** The gas remains dark.
- **Notes:** 12w / 11w; 4w / 4w. Glass-tube spark contrast between natural gas vs helium; zero context negation, parent for `CF06j`.

### CF06c (`fuel_gases_vs_inert_nonflammable_gases` | `kitchen_burner_gas_vs_co2` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli clicks a kitchen stove igniter beside a jet of natural gas.
- **C2:** Eli clicks a kitchen stove igniter beside a jet of carbon dioxide.
- **T1:** The ring catches blue fire.
- **T2:** The ring sits completely cold.
- **Notes:** 12w / 12w; 5w / 5w. Kitchen-stove igniter contrast between natural gas vs carbon dioxide.

### CF06d (`fuel_gases_vs_inert_nonflammable_gases` | `torch_butane_vs_nitrogen` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate triggers a pocket torch valve releasing butane past a striker.
- **C2:** Kate triggers a pocket torch valve releasing nitrogen past a striker.
- **T1:** The nozzle flares with fire.
- **T2:** The nozzle keeps unlit.
- **Notes:** 11w / 11w; 5w / 4w. Pocket-torch striker contrast between butane vs nitrogen.

### CF06e (`fuel_gases_vs_inert_nonflammable_gases` | `pilot_propane_vs_water_vapor` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A street cook vents propane past a glowing stove pilot.
- **C2:** A street cook vents water vapor past a glowing stove pilot.
- **T1:** The stove ignites quickly.
- **T2:** The stove holds dark.
- **Notes:** 10w / 11w; 4w / 4w. Stove-pilot contrast between propane vs water vapor.

### CF06f (`fuel_gases_vs_inert_nonflammable_gases` | `canister_butane_vs_co2_spark` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo releases butane from a camp canister past a hot spark.
- **C2:** Leo releases carbon dioxide from a camp canister past a hot spark.
- **T1:** The jet bursts into fire.
- **T2:** The jet snuffs the spark.
- **Notes:** 11w / 12w; 5w / 5w. Camp-canister spark contrast between butane vs carbon dioxide.

### CF06g (`fuel_gases_vs_inert_nonflammable_gases` | `welder_propane_vs_helium` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A welder opens a torch valve feeding propane past a striker.
- **C2:** A welder opens a torch valve feeding helium past a striker.
- **T1:** The tip burns steadily.
- **T2:** The tip resists ignition.
- **Notes:** 11w / 11w; 4w / 4w. Welder-striker contrast between propane vs helium.

### CF06h (`fuel_gases_vs_inert_nonflammable_gases` | `jets_propane_vs_nitrogen_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sparked equally in air, the left jet vents propane and the right jet vents nitrogen.
- **C2:** Sparked equally in air, the left jet vents nitrogen and the right jet vents propane.
- **T1:** The left jet blazes.
- **T2:** The right jet blazes.
- **Notes:** 15w / 15w; 4w / 4w. Exact word-bag object swap contrasting propane vs nitrogen jets; parent for converse `CF06k`.

### CF06i (`fuel_gases_vs_inert_nonflammable_gases` | `valve_propane_vs_nitrogen` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CF06a` | `matter_class=gas` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya turns a camp stove valve releasing propane past a clicking igniter.
- **C2:** Maya turns a camp stove valve releasing nitrogen past a clicking igniter.
- **T1:** The burner lights right away.
- **T2:** The burner stays unlit.
- **Notes:** 12w / 12w; 5w / 4w. Matched synonym-predicate twin of `CF06a` replacing `opens` with `turns`.

### CF06j (`fuel_gases_vs_inert_nonflammable_gases` | `tube_natural_gas_vs_helium` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CF06b` | `matter_class=gas` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A spark clicks inside a glass tube holding natural gas and air.
- **C2:** A spark clicks inside a glass tube holding helium and air.
- **T1:** The gas does not stay dark.
- **T2:** The gas does not catch fire.
- **Notes:** 12w / 11w; 6w / 6w. Matched negated-target twin of `CF06b` with zero negation words in either context.

### CF06k (`fuel_gases_vs_inert_nonflammable_gases` | `jets_propane_vs_nitrogen_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CF06h` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sparked equally in air, the left jet vents propane and the right jet vents nitrogen.
- **C2:** Sparked equally in air, the left jet vents nitrogen and the right jet vents propane.
- **T1:** The right jet stays dark.
- **T2:** The left jet stays dark.
- **Notes:** 15w / 15w; 5w / 5w. Matched converse-polarity twin of `CF06h` querying the nonburning nitrogen jet.

---

### Sub-scenario 2.3: `wick_and_hot_pan_oil_burning_vs_nonburning_liquids` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Drawn up a wick (`lamp oil`, `kerosene`, `candle wax`, `olive oil`, `diesel`) or overheated until smoking in a pan (`cooking oil`, `peanut oil`, `sesame oil`), oils burn cleanly, whereas aqueous liquids (`water`, `clear broth`, `vinegar`, `tomato juice`, `orange juice`, `milk`, `black coffee`) only boil, steam, or sputter out.*

### CF07a (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `wick_lamp_oil_vs_water` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen touches a match to a lantern wick soaked in lamp oil.
- **C2:** Owen touches a match to a lantern wick soaked in water.
- **T1:** The wick burns steadily.
- **T2:** The wick sputters out.
- **Notes:** 12w / 11w; 4w / 4w. Lantern-wick contrast between lamp oil vs water; parent for `CF07i`.

### CF07b (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `skillet_cooking_oil_vs_broth` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Overheated until smoking, a skillet of cooking oil meets a burner spark.
- **C2:** Overheated until steaming, a skillet of clear broth meets a burner spark.
- **T1:** The skillet catches fire.
- **T2:** The skillet only boils.
- **Notes:** 12w / 12w; 4w / 4w. Overheated-skillet contrast between cooking oil vs clear broth; zero context negation, parent for `CF07j`.

### CF07c (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `cord_kerosene_vs_vinegar` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker strikes a match against a cord soaked in kerosene.
- **C2:** A worker strikes a match against a cord soaked in vinegar.
- **T1:** The cord flares bright.
- **T2:** The cord stays unlit.
- **Notes:** 11w / 11w; 4w / 4w. Wick-cord contrast between kerosene vs vinegar; parent for past-tense `CF07k`.

### CF07d (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `pan_peanut_oil_vs_tomato_juice` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A cook heats peanut oil past smoking beside a lit stove burner.
- **C2:** A cook heats tomato juice until boiling beside a lit stove burner.
- **T1:** The pan ignites suddenly.
- **T2:** The pan steams harmlessly.
- **Notes:** 12w / 12w; 4w / 4w. Overheated-pan contrast between peanut oil vs tomato juice.

### CF07e (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `candle_wick_wax_vs_orange_juice` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mia lights a candle wick drawing melted candle wax upward.
- **C2:** Mia lights a candle wick drawing orange juice upward.
- **T1:** The wick glows brightly.
- **T2:** The wick dies immediately.
- **Notes:** 10w / 9w; 4w / 4w. Candle-wick contrast between melted candle wax vs orange juice.

### CF07f (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `bowl_wick_olive_oil_vs_milk` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora lights a cotton wick resting in a bowl of olive oil.
- **C2:** Nora lights a cotton wick resting in a bowl of milk.
- **T1:** The wick keeps lit.
- **T2:** The wick remains dark.
- **Notes:** 12w / 11w; 4w / 4w. Oil-lamp bowl contrast between olive oil vs milk.

### CF07g (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `wok_sesame_oil_vs_black_coffee` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A vendor overheats sesame oil in a wok near a gas pilot.
- **C2:** A vendor overheats black coffee in a wok near a gas pilot.
- **T1:** The wok bursts into fire.
- **T2:** The wok bubbles with steam.
- **Notes:** 12w / 12w; 5w / 5w. Overheated-wok contrast between sesame oil vs black coffee.

### CF07h (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `lamps_diesel_vs_water_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Lit equally on wicks, the left lamp holds diesel and the right lamp holds water.
- **C2:** Lit equally on wicks, the left lamp holds water and the right lamp holds diesel.
- **T1:** The left lamp shines.
- **T2:** The right lamp shines.
- **Notes:** 15w / 15w; 4w / 4w. Exact word-bag object swap contrasting diesel vs water on wicks; parent for converse `CF07l`.

### CF07i (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `wick_lamp_oil_vs_water` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CF07a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen holds a match to a lantern wick soaked in lamp oil.
- **C2:** Owen holds a match to a lantern wick soaked in water.
- **T1:** The wick burns steadily.
- **T2:** The wick sputters out.
- **Notes:** 12w / 11w; 4w / 4w. Matched synonym-predicate twin of `CF07a` replacing `touches` with `holds`.

### CF07j (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `skillet_cooking_oil_vs_broth` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CF07b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Overheated until smoking, a skillet of cooking oil meets a burner spark.
- **C2:** Overheated until steaming, a skillet of clear broth meets a burner spark.
- **T1:** The skillet does not just boil.
- **T2:** The skillet does not catch fire.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `CF07b` with zero negation words in either context.

### CF07k (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `cord_kerosene_vs_vinegar` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CF07c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker struck a match against a cord soaked in kerosene.
- **C2:** A worker struck a match against a cord soaked in vinegar.
- **T1:** The cord flared bright.
- **T2:** The cord stayed unlit.
- **Notes:** 11w / 11w; 4w / 4w. Matched past-tense twin of `CF07c`.

### CF07l (`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `lamps_diesel_vs_water_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CF07h` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Lit equally on wicks, the left lamp holds diesel and the right lamp holds water.
- **C2:** Lit equally on wicks, the left lamp holds water and the right lamp holds diesel.
- **T1:** The right lamp stays unlit.
- **T2:** The left lamp stays unlit.
- **Notes:** 15w / 15w; 5w / 5w. Matched converse-polarity twin of `CF07h` querying the unlit water lamp.

---

### Sub-scenario 2.4: `reverse_fluid_and_gas_combustion_diagnosis` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Observing spark ignition, burner lighting, wick burning, or pan fire vs. snuffing sparks and boiling diagnoses either the hidden fluid (`natural gas` vs `carbon dioxide`, `lamp oil` vs `water`, `rubbing alcohol` vs `vinegar`, `butane` vs `nitrogen`, `sesame oil` vs `clear broth`, `mineral spirits` vs `maple syrup`, `propane`) or liquid flammability.*

### CF08a (`reverse_fluid_and_gas_combustion_diagnosis` | `line_natural_gas_vs_co2_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Flowing past a clicking stove igniter, a gas lights into steady blue fire.
- **C2:** Flowing past a clicking stove igniter, a gas leaves the burner dark and unlit.
- **T1:** The line carries natural gas.
- **T2:** The line carries carbon dioxide.
- **Notes:** 13w / 14w; 5w / 5w. Reverse stove-line gas diagnosis contrasting natural gas vs carbon dioxide; parent for `CF08j`.

### CF08b (`reverse_fluid_and_gas_combustion_diagnosis` | `lantern_lamp_oil_vs_water_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaked into a lantern wick and lit, a clear liquid burns steadily.
- **C2:** Soaked into a lantern wick and lit, a clear liquid douses the match.
- **T1:** The lantern holds lamp oil.
- **T2:** The lantern holds water.
- **Notes:** 12w / 13w; 5w / 4w. Reverse lantern-wick diagnosis contrasting lamp oil vs water; parent for past-tense `CF08k`.

### CF08c (`reverse_fluid_and_gas_combustion_diagnosis` | `dish_alcohol_vs_vinegar_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Hit by a bench spark, clear liquid in an open dish bursts into fire.
- **C2:** Hit by a bench spark, clear liquid in an open dish snuffs the spark.
- **T1:** The dish contains rubbing alcohol.
- **T2:** The dish contains vinegar.
- **Notes:** 14w / 14w; 5w / 4w. Reverse open-dish spark diagnosis contrasting rubbing alcohol vs vinegar.

### CF08d (`reverse_fluid_and_gas_combustion_diagnosis` | `tank_butane_vs_nitrogen_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Released from a pocket valve past a striker, a gas flares bright.
- **C2:** Released from a pocket valve past a striker, a gas leaves the striker dark.
- **T1:** The tank stores butane.
- **T2:** The tank stores nitrogen.
- **Notes:** 12w / 14w; 4w / 4w. Reverse pocket-tank gas diagnosis contrasting butane vs nitrogen.

### CF08e (`reverse_fluid_and_gas_combustion_diagnosis` | `wok_sesame_oil_vs_broth_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Heated past smoking beside a gas burner, liquid in a wok catches fire.
- **C2:** Heated until boiling beside a gas burner, liquid in a wok only steams.
- **T1:** The wok cooks sesame oil.
- **T2:** The wok cooks clear broth.
- **Notes:** 13w / 13w; 5w / 5w. Reverse overheated-wok diagnosis contrasting sesame oil vs clear broth.

### CF08f (`reverse_fluid_and_gas_combustion_diagnosis` | `tray_flammable_vs_nonflammable_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Touched by a striker spark, a thin liquid in a tray flashes into fire.
- **C2:** Touched by a striker spark, a thin liquid in a tray snuffs the spark.
- **T1:** The liquid burns readily.
- **T2:** The liquid resists ignition.
- **Notes:** 14w / 14w; 4w / 4w. Reverse spark-ignition flammability diagnosis for an anonymous liquid.

### CF08g (`reverse_fluid_and_gas_combustion_diagnosis` | `floor_mineral_spirits_vs_syrup_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Touched by a hot spark on the shop floor, a spill flares bright.
- **C2:** Touched by a hot spark on the shop floor, a spill sits unburned.
- **T1:** The spill consists of mineral spirits.
- **T2:** The spill consists of maple syrup.
- **Notes:** 13w / 13w; 6w / 6w. Reverse floor-spill spark diagnosis contrasting mineral spirits vs maple syrup.

### CF08h (`reverse_fluid_and_gas_combustion_diagnosis` | `tubes_propane_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sparked equally in glass tubes, the left gas flashes bright and the right gas stays dark.
- **C2:** Sparked equally in glass tubes, the left gas stays dark and the right gas flashes bright.
- **T1:** The left gas is propane.
- **T2:** The right gas is propane.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag object swap diagnosing which tube holds propane; parent for `CF08i`.

### CF08i (`reverse_fluid_and_gas_combustion_diagnosis` | `tubes_propane_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=CF08h` | `matter_class=gas` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Sparked equally in glass tubes, the right gas stays dark and the left gas flashes bright.
- **C2:** Sparked equally in glass tubes, the right gas flashes bright and the left gas stays dark.
- **T1:** The left gas is propane.
- **T2:** The right gas is propane.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `CF08h`, preserving every word while naming the dark gas first.

### CF08j (`reverse_fluid_and_gas_combustion_diagnosis` | `line_natural_gas_vs_co2_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CF08a` | `matter_class=gas` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Flowing past a clicking stove igniter, a gas lights into steady blue fire.
- **C2:** Flowing past a clicking stove igniter, a gas leaves the burner dark and unlit.
- **T1:** The line supplies natural gas.
- **T2:** The line supplies carbon dioxide.
- **Notes:** 13w / 14w; 5w / 5w. Matched target-synonym twin of `CF08a` holding contexts fixed.

### CF08k (`reverse_fluid_and_gas_combustion_diagnosis` | `lantern_lamp_oil_vs_water_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CF08b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaked into a lantern wick and lit, a clear liquid burned steadily.
- **C2:** Soaked into a lantern wick and lit, a clear liquid doused the match.
- **T1:** The lantern held lamp oil.
- **T2:** The lantern held water.
- **Notes:** 12w / 13w; 5w / 4w. Matched past-tense twin of `CF08b`.

---

## Skill 3: `oxygen_supply_smothering_and_moisture_effects` (`CF09a–CF12k`, 4 sub-scenarios, 45 pairs: 32 core + 13 ctrl)

*Plain definition: Tests the fire triangle across explicit oxygen-cutoff baselines and physical barriers (`glass` jar vs `wire mesh` hood, tight `steel` lid, `wool` fire blanket, `dry sand`, `baking soda`, `carbon dioxide` vs `oxygen`), airflow venting on glowing coals and wood embers (`grill` vents, forge bellows, woodstove draft, campfire fanning, `oxygen` vs `nitrogen`, open grate vs ash burial, fireplace flue), wet vs. dry fuel ignition (`pine wood`, `cardboard`, `straw`, `cotton cloth`, `burlap`, `oak wood` shavings vs `water`, `sawdust`), and reverse diagnosis with explicit timelines.*

### Sub-scenario 3.1: `smothering_and_oxygen_cutoff` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Cutting off fresh oxygen (`oxygen` shut off, tight `glass` jar, tight `steel` lid, heavy `wool` blanket, `dry sand`, `baking soda`, `carbon dioxide`) extinguishes candles, grease fires, and glowing embers within seconds or right away, whereas supplying oxygen or leaving fire open (`wire mesh` hood, `pine wood` twigs, `sawdust`, `oxygen`) keeps it burning.*

### CF09a (`smothering_and_oxygen_cutoff` | `chamber_oxygen_cutoff_vs_supply` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Maya shuts off fresh oxygen to a burning candle in a chamber.
- **C2:** Maya supplies fresh oxygen to a burning candle in a chamber.
- **T1:** The candle goes out within seconds.
- **T2:** The candle burns steadily on.
- **Notes:** 12w / 11w; 6w / 5w. Direct oxygen-cutoff baseline; parent for passive `CF09j`.

### CF09b (`smothering_and_oxygen_cutoff` | `jar_vs_mesh_candle_smother` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora lowers a tight glass jar upside down over a burning candle.
- **C2:** Nora lowers an open wire mesh hood upside down over a burning candle.
- **T1:** The candle fades within moments.
- **T2:** The candle glows steadily on.
- **Notes:** 12w / 13w; 5w / 5w. Inverted-glass vs wire-mesh smothering contrast; parent for `CF09k`.

### CF09c (`smothering_and_oxygen_cutoff` | `skillet_steel_lid_vs_open` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli drops a tight steel lid onto burning cooking oil in a skillet.
- **C2:** Eli leaves burning cooking oil in a skillet open to kitchen air.
- **T1:** The fire stops within seconds.
- **T2:** The fire roars steadily on.
- **Notes:** 13w / 12w; 5w / 5w. Tight steel-lid vs open-air contrast over burning cooking oil.

### CF09d (`smothering_and_oxygen_cutoff` | `wool_blanket_burlap_smother` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Ben presses a heavy wool blanket tightly over a burning burlap mat.
- **C2:** Ben holds a heavy wool blanket aside from a burning burlap mat.
- **T1:** The fire smothers within seconds.
- **T2:** The fire spreads on.
- **Notes:** 12w / 12w; 5w / 4w. Wool fire-blanket smothering contrast over a burning burlap mat.

### CF09e (`smothering_and_oxygen_cutoff` | `sand_vs_twigs_campfire` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen dumps shovels of dry sand over burning pine wood camp logs.
- **C2:** Owen tosses handfuls of dry pine wood twigs onto burning camp logs.
- **T1:** The embers cool right away.
- **T2:** The embers flare right up.
- **Notes:** 12w / 12w; 5w / 5w. Campfire smothering contrast between dry sand vs dry pine wood twigs.

### CF09f (`smothering_and_oxygen_cutoff` | `baking_soda_vs_sawdust_grease` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate pours baking soda thickly across a burning grease pan.
- **C2:** Kate pours dry sawdust thickly across a burning grease pan.
- **T1:** The pan darkens right away.
- **T2:** The pan blazes right up.
- **Notes:** 10w / 10w; 5w / 5w. Grease-pan smothering contrast between baking soda vs dry sawdust.

### CF09g (`smothering_and_oxygen_cutoff` | `co2_vs_oxygen_splint_jar` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Leo lowers a glowing oak wood splint into a jar of carbon dioxide.
- **C2:** Leo lowers a glowing oak wood splint into a jar of oxygen.
- **T1:** The splint blacks out within seconds.
- **T2:** The splint bursts bright within seconds.
- **Notes:** 13w / 12w; 6w / 6w. Gas-jar contrast between carbon dioxide vs oxygen on a glowing oak wood splint.

### CF09h (`smothering_and_oxygen_cutoff` | `pans_lid_vs_open_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Holding burning cooking oil, the left pan gets a tight steel lid and the right pan stays open.
- **C2:** Holding burning cooking oil, the left pan stays open and the right pan gets a tight steel lid.
- **T1:** The left fire dies out within seconds.
- **T2:** The right fire dies out within seconds.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag object swap contrasting lid vs open air; parent for `CF09i`.

### CF09i (`smothering_and_oxygen_cutoff` | `pans_lid_vs_open_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CF09h` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Holding burning cooking oil, the right pan stays open and the left pan gets a tight steel lid.
- **C2:** Holding burning cooking oil, the right pan gets a tight steel lid and the left pan stays open.
- **T1:** The left fire dies out within seconds.
- **T2:** The right fire dies out within seconds.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `CF09h`, preserving every word while naming open pan first.

### CF09j (`smothering_and_oxygen_cutoff` | `chamber_oxygen_cutoff_vs_supply` | `condition_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CF09a` | `matter_class=gas` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Fresh oxygen to a burning candle in a chamber is shut off by Maya.
- **C2:** Fresh oxygen to a burning candle in a chamber is supplied by Maya.
- **T1:** The candle goes out within seconds.
- **T2:** The candle burns steadily on.
- **Notes:** 14w / 13w; 6w / 5w. Matched passive-voice twin of `CF09a`.

### CF09k (`smothering_and_oxygen_cutoff` | `jar_vs_mesh_candle_smother` | `form_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CF09b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora lowers a tight glass jar upside down over a burning candle.
- **C2:** Nora lowers an open wire mesh hood upside down over a burning candle.
- **T1:** The candle extinguishes within moments.
- **T2:** The candle shines steadily on.
- **Notes:** 12w / 13w; 5w / 5w. Matched target-synonym twin of `CF09b` holding contexts fixed.

---

### Sub-scenario 3.2: `airflow_venting_and_ember_glow` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Opening vents, pumping forge bellows, opening stove or fireplace drafts, raising charcoal onto an open grate, fanning campfire embers, or lowering an ember into `oxygen` increases glow and burning over minutes or moments, whereas shutting vents, blocking air, burying embers in ash or earth, or lowering an ember into `nitrogen` dims and cools them.*

### CF10a (`airflow_venting_and_ember_glow` | `grill_vent_open_vs_shut` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Maya opens the bottom air vent wide on a grill full of glowing charcoal.
- **C2:** Maya shuts the bottom air vent tight on a grill full of glowing charcoal.
- **T1:** The coals brighten over minutes.
- **T2:** The coals darken over minutes.
- **Notes:** 14w / 14w; 5w / 5w. Grill bottom-vent airflow contrast over glowing charcoal; parent for `CF10i`.

### CF10b (`airflow_venting_and_ember_glow` | `bellows_pumping_vs_blocked_forge` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A smith pumps bellows driving steady fresh air through dull forge charcoal.
- **C2:** A smith blocks the air intake starving fresh air to dull forge charcoal.
- **T1:** The charcoal glows hot within moments.
- **T2:** The charcoal cools gray within moments.
- **Notes:** 12w / 13w; 6w / 6w. Forge-bellows vs blocked-intake contrast; zero context negation, parent for `CF10j`.

### CF10c (`airflow_venting_and_ember_glow` | `woodstove_draft_oak_logs` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen leaves a cabin woodstove draft lever wide open over smoldering oak wood.
- **C2:** Owen slides a cabin woodstove draft lever shut tight over smoldering oak wood.
- **T1:** The logs roar bright within minutes.
- **T2:** The logs die down within minutes.
- **Notes:** 13w / 13w; 6w / 6w. Woodstove draft-lever contrast over smoldering oak wood.

### CF10d (`airflow_venting_and_ember_glow` | `fanning_campfire_vs_earth_cover` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo gently fans steady air across glowing pine wood campfire embers.
- **C2:** Leo packs damp earth thickly over glowing pine wood campfire embers.
- **T1:** The embers spark right up.
- **T2:** The embers fade right out.
- **Notes:** 11w / 11w; 5w / 5w. Gentle campfire fanning vs packed damp earth contrast.

### CF10e (`airflow_venting_and_ember_glow` | `oxygen_vs_nitrogen_cotton_ember` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Nora drops a smoldering cotton cloth wad into pure oxygen.
- **C2:** Nora drops a smoldering cotton cloth wad into pure nitrogen.
- **T1:** The wad bursts into fire.
- **T2:** The wad goes cold quickly.
- **Notes:** 10w / 10w; 5w / 5w. Pure oxygen vs pure nitrogen contrast on smoldering cotton cloth.

### CF10f (`airflow_venting_and_ember_glow` | `open_grate_vs_deep_ash_brazier` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A street vendor lifts burning charcoal onto an airy wire mesh grate.
- **C2:** A street vendor buries burning charcoal deep under heavy loose ash.
- **T1:** The coals burn briskly over minutes.
- **T2:** The coals fizzle out over minutes.
- **Notes:** 12w / 11w; 6w / 6w. Elevated wire-mesh grate vs ash-burial contrast on burning charcoal.

### CF10g (`airflow_venting_and_ember_glow` | `fireplace_flue_open_vs_closed` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Kate opens the chimney damper letting brisk draft feed burning oak wood.
- **C2:** Kate closes the chimney damper sealing the flue over burning oak wood.
- **T1:** The hearth leaps alive within moments.
- **T2:** The hearth chokes down within moments.
- **Notes:** 12w / 12w; 6w / 6w. Chimney-damper draft contrast over burning oak wood.

### CF10h (`airflow_venting_and_ember_glow` | `grills_vent_open_vs_shut_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Holding glowing charcoal, the left grill keeps its vent open and the right grill keeps its vent shut.
- **C2:** Holding glowing charcoal, the left grill keeps its vent shut and the right grill keeps its vent open.
- **T1:** The left coals blaze bright over minutes.
- **T2:** The right coals blaze bright over minutes.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag object swap contrasting open vs shut grill vents; parent for converse `CF10k`.

### CF10i (`airflow_venting_and_ember_glow` | `grill_vent_open_vs_shut` | `condition_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CF10a` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Maya widens the bottom air vent fully on a grill full of glowing charcoal.
- **C2:** Maya closes the bottom air vent tightly on a grill full of glowing charcoal.
- **T1:** The coals brighten over minutes.
- **T2:** The coals darken over minutes.
- **Notes:** 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `CF10a` replacing `opens`/`shuts` with `widens`/`closes`.

### CF10j (`airflow_venting_and_ember_glow` | `bellows_pumping_vs_blocked_forge` | `condition_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CF10b` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A smith pumps bellows driving steady fresh air through dull forge charcoal.
- **C2:** A smith blocks the air intake starving fresh air to dull forge charcoal.
- **T1:** The charcoal does not stay dull.
- **T2:** The charcoal does not glow hot.
- **Notes:** 12w / 13w; 6w / 6w. Matched negated-target twin of `CF10b` with zero negation words in either context.

### CF10k (`airflow_venting_and_ember_glow` | `grills_vent_open_vs_shut_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CF10h` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Holding glowing charcoal, the left grill keeps its vent open and the right grill keeps its vent shut.
- **C2:** Holding glowing charcoal, the left grill keeps its vent shut and the right grill keeps its vent open.
- **T1:** The right coals dim low over minutes.
- **T2:** The left coals dim low over minutes.
- **Notes:** 18w / 18w; 7w / 7w. Matched converse-polarity twin of `CF10h` querying the dimming shut grill.

---

### Sub-scenario 3.3: `moisture_and_wet_vs_dry_ignition` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Applied across matches, camp lighters, flint sparks, focused sunlight, gas burners, grinder sparks, and firepit coals, dry combustibles (`pine wood`, `cardboard`, `straw`, `cotton cloth`, `burlap`, `oak wood` shavings, `sawdust`) ignite rapidly, whereas soaked or damp fuels steam, hiss, and stay unlit, and `water` douses embers.*

### CF11a (`moisture_and_wet_vs_dry_ignition` | `match_dry_vs_soaked_pine_twigs` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya holds a lit match under dry pine wood twigs for several seconds.
- **C2:** Maya holds a lit match under soaked pine wood twigs for several seconds.
- **T1:** The twigs catch fire fast.
- **T2:** The twigs only steam dimly.
- **Notes:** 13w / 13w; 5w / 5w. Lit-match moisture contrast between dry vs soaked pine wood twigs; parent for `CF11i`.

### CF11b (`moisture_and_wet_vs_dry_ignition` | `lighter_dry_vs_wet_cardboard` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben aims a hot camp lighter at a dry cardboard tray for moments.
- **C2:** Ben aims a hot camp lighter at a wet cardboard tray for moments.
- **T1:** The tray ignites right away.
- **T2:** The tray stays wet and unlit.
- **Notes:** 13w / 13w; 5w / 6w. Camp-lighter moisture contrast between dry vs wet cardboard tray; zero context negation, parent for `CF11j`.

### CF11c (`moisture_and_wet_vs_dry_ignition` | `flint_dry_vs_drenched_straw` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo strikes bright flint sparks into dry straw beside camp.
- **C2:** Leo strikes bright flint sparks into drenched straw beside camp.
- **T1:** The straw flares bright quickly.
- **T2:** The straw rests cool inside.
- **Notes:** 10w / 10w; 5w / 5w. Flint-sparks moisture contrast between dry vs drenched straw; parent for `CF11k`.

### CF11d (`moisture_and_wet_vs_dry_ignition` | `sunbeam_dry_vs_damp_cotton` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora focuses sunlight through a lens onto dry cotton cloth for moments.
- **C2:** Nora focuses sunlight through a lens onto damp cotton cloth for moments.
- **T1:** The cloth chars and smokes.
- **T2:** The cloth dries out harmlessly.
- **Notes:** 12w / 12w; 5w / 5w. Focused-sunlight moisture contrast between dry vs damp cotton cloth.

### CF11e (`moisture_and_wet_vs_dry_ignition` | `burner_dry_vs_soaked_burlap` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Omar holds a dry burlap sack edge above a lit stove burner.
- **C2:** Omar holds a soaked burlap sack edge above a lit stove burner.
- **T1:** The edge blazes quickly.
- **T2:** The edge hisses safely.
- **Notes:** 12w / 12w; 4w / 4w. Stove-burner moisture contrast between dry vs soaked burlap.

### CF11f (`moisture_and_wet_vs_dry_ignition` | `shavings_vs_water_embers` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate tosses dry oak wood shavings onto glowing firepit embers.
- **C2:** Kate splashes cold water directly onto glowing firepit embers.
- **T1:** The pit leaps alive immediately.
- **T2:** The pit sizzles out immediately.
- **Notes:** 10w / 9w; 5w / 5w. Firepit-ember contrast between dry oak wood shavings vs cold water.

### CF11g (`moisture_and_wet_vs_dry_ignition` | `grinder_dry_vs_wet_sawdust` | `condition_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Hot grinder sparks rain onto a pile of dry sawdust.
- **C2:** Hot grinder sparks rain onto a pile of wet sawdust.
- **T1:** The pile smolders and burns.
- **T2:** The pile cools every spark.
- **Notes:** 10w / 10w; 5w / 5w. Grinder-sparks moisture contrast between dry vs wet sawdust.

### CF11h (`moisture_and_wet_vs_dry_ignition` | `pine_sticks_dry_vs_wet_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Lit by matches, the left sticks are dry pine wood and the right sticks are wet pine wood.
- **C2:** Lit by matches, the left sticks are wet pine wood and the right sticks are dry pine wood.
- **T1:** The left sticks kindle quickly.
- **T2:** The right sticks kindle quickly.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting dry vs wet pine wood sticks; parent for converse `CF11l`.

### CF11i (`moisture_and_wet_vs_dry_ignition` | `match_dry_vs_soaked_pine_twigs` | `condition_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CF11a` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya presses a lit match under dry pine wood twigs for several seconds.
- **C2:** Maya presses a lit match under soaked pine wood twigs for several seconds.
- **T1:** The twigs catch fire fast.
- **T2:** The twigs only steam dimly.
- **Notes:** 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `CF11a` replacing `holds` with `presses`.

### CF11j (`moisture_and_wet_vs_dry_ignition` | `lighter_dry_vs_wet_cardboard` | `condition_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CF11b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben aims a hot camp lighter at a dry cardboard tray for moments.
- **C2:** Ben aims a hot camp lighter at a wet cardboard tray for moments.
- **T1:** The tray does not stay unlit.
- **T2:** The tray does not catch fire.
- **Notes:** 13w / 13w; 6w / 6w. Matched negated-target twin of `CF11b` with zero negation words in either context.

### CF11k (`moisture_and_wet_vs_dry_ignition` | `flint_dry_vs_drenched_straw` | `condition_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CF11c` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo struck bright flint sparks into dry straw beside camp.
- **C2:** Leo struck bright flint sparks into drenched straw beside camp.
- **T1:** The straw flared bright quickly.
- **T2:** The straw rested cool inside.
- **Notes:** 10w / 10w; 5w / 5w. Matched past-tense twin of `CF11c`.

### CF11l (`moisture_and_wet_vs_dry_ignition` | `pine_sticks_dry_vs_wet_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CF11h` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Lit by matches, the left sticks are dry pine wood and the right sticks are wet pine wood.
- **C2:** Lit by matches, the left sticks are wet pine wood and the right sticks are dry pine wood.
- **T1:** The right sticks sputter unlit.
- **T2:** The left sticks sputter unlit.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `CF11h` querying the wet pine wood sticks.

---

### Sub-scenario 3.4: `reverse_oxygen_and_moisture_diagnosis` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Observing candle extinction over moments, ember brightening over minutes, splint flare vs extinguishing, steaming vs ignition, or coal hissing vs flashing diagnoses the cover material (`glass` vs `wire mesh`), vent state (open vs shut), gas (`oxygen` vs `carbon dioxide`), moisture state (soaked wet vs bone dry), solid (`dry sand` vs `sawdust`), oxygen cutoff, or liquid (`water` vs `lighter fluid`).*

### CF12a (`reverse_oxygen_and_moisture_diagnosis` | `jar_vs_mesh_cover_reverse` | `outcome_swap__form_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set under a lowered cover, a burning candle goes out within moments.
- **C2:** Set under a lowered cover, a burning candle burns on within moments.
- **T1:** The cover uses solid glass.
- **T2:** The cover uses wire mesh.
- **Notes:** 12w / 12w; 5w / 5w. Reverse smothering-cover diagnosis contrasting solid glass vs wire mesh; parent for `CF12j`.

### CF12b (`reverse_oxygen_and_moisture_diagnosis` | `grill_vent_open_vs_shut_reverse` | `outcome_swap__condition_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Glowing inside a covered charcoal grill, the coals brighten steadily over minutes.
- **C2:** Glowing inside a covered charcoal grill, the coals dim gray over minutes.
- **T1:** The grill keeps vents open.
- **T2:** The grill keeps vents shut.
- **Notes:** 12w / 12w; 5w / 5w. Reverse grill-airflow diagnosis contrasting open vs shut vents; parent for past-tense `CF12k`.

### CF12c (`reverse_oxygen_and_moisture_diagnosis` | `oxygen_vs_co2_splint_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Lowered into a clear jar, a glowing oak wood splint flares bright within seconds.
- **C2:** Lowered into a clear jar, a glowing oak wood splint dies out within seconds.
- **T1:** The jar contains oxygen.
- **T2:** The jar contains carbon dioxide.
- **Notes:** 14w / 14w; 4w / 5w. Reverse gas-jar diagnosis contrasting oxygen vs carbon dioxide.

### CF12d (`reverse_oxygen_and_moisture_diagnosis` | `wet_vs_dry_kindling_reverse` | `outcome_swap__condition_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Touched by one match for moments, pine wood kindling stays unlit and steams.
- **C2:** Touched by one match for moments, pine wood kindling catches fire right away.
- **T1:** The kindling feels soaked wet.
- **T2:** The kindling feels bone dry.
- **Notes:** 13w / 13w; 5w / 5w. Reverse moisture-ignition diagnosis contrasting soaked wet vs bone dry pine wood kindling.

### CF12e (`reverse_oxygen_and_moisture_diagnosis` | `sand_vs_sawdust_embers_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Dumped onto glowing embers, a dry scoop snuffs the fire right away.
- **C2:** Dumped onto glowing embers, a dry scoop bursts into fire right away.
- **T1:** The scoop carries dry sand.
- **T2:** The scoop carries sawdust.
- **Notes:** 12w / 12w; 5w / 4w. Reverse ember-scoop diagnosis contrasting dry sand vs sawdust.

### CF12f (`reverse_oxygen_and_moisture_diagnosis` | `oxygen_cutoff_vs_supply_reverse` | `outcome_swap__condition_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=gas` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Inside a test box, a lit candle goes out within seconds.
- **C2:** Inside a test box, a lit candle burns steady for minutes.
- **T1:** The chamber seals off oxygen.
- **T2:** The chamber draws in oxygen.
- **Notes:** 11w / 11w; 5w / 5w. Reverse oxygen-cutoff diagnosis for an anonymous candle chamber.

### CF12g (`reverse_oxygen_and_moisture_diagnosis` | `water_vs_lighter_fluid_coals_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Poured onto glowing coals, a clear liquid hisses them out right away.
- **C2:** Poured onto glowing coals, a clear liquid lights them up right away.
- **T1:** The bottle holds water.
- **T2:** The bottle holds lighter fluid.
- **Notes:** 12w / 12w; 4w / 5w. Reverse coals-liquid diagnosis contrasting water vs lighter fluid.

### CF12h (`reverse_oxygen_and_moisture_diagnosis` | `covers_smother_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=gas` | `material_evidence=anonymous_substance` | `setting=household`)
- **C1:** Over lit candles, the left candle dies within moments and the right candle stays lit.
- **C2:** Over lit candles, the left candle stays lit and the right candle dies within moments.
- **T1:** The left cover blocks air.
- **T2:** The right cover blocks air.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag object swap diagnosing which cover blocks air; parent for `CF12i`.

### CF12i (`reverse_oxygen_and_moisture_diagnosis` | `covers_smother_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=CF12h` | `matter_class=gas` | `material_evidence=anonymous_substance` | `setting=household`)
- **C1:** Over lit candles, the right candle stays lit and the left candle dies within moments.
- **C2:** Over lit candles, the right candle dies within moments and the left candle stays lit.
- **T1:** The left cover blocks air.
- **T2:** The right cover blocks air.
- **Notes:** 15w / 15w; 5w / 5w. Strict mention-order twin of `CF12h`, preserving every word while naming the lit candle first.

### CF12j (`reverse_oxygen_and_moisture_diagnosis` | `jar_vs_mesh_cover_reverse` | `outcome_swap__form_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CF12a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Set under a lowered cover, a burning candle goes out within moments.
- **C2:** Set under a lowered cover, a burning candle burns on within moments.
- **T1:** The candle sits under glass.
- **T2:** The candle sits under wire mesh.
- **Notes:** 12w / 12w; 5w / 6w. Matched target-synonym twin of `CF12a` holding contexts fixed.

### CF12k (`reverse_oxygen_and_moisture_diagnosis` | `grill_vent_open_vs_shut_reverse` | `outcome_swap__condition_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CF12b` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Glowing inside a covered charcoal grill, the coals brightened steadily over minutes.
- **C2:** Glowing inside a covered charcoal grill, the coals dimmed gray over minutes.
- **T1:** The grill kept vents open.
- **T2:** The grill kept vents shut.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense twin of `CF12b`.

---

## Skill 4: `combustion_and_fire_dissociation` (`CF13a–CF16l`, 4 sub-scenarios, 47 pairs: 32 core + 15 ctrl; 2 grids)

*Plain definition: Tests combustion physics when superficial surface cues conflict with material chemistry or the fire triangle—thickness vs. solid flammability (`CF13`, strict 2×2 grid), liquid clarity/color vs. flammability (`CF14`), fuel pile size vs. oxygen cutoff and moisture (`CF15`), and weight/bulk vs. fire resistance (`CF16`, strict 2×2 grid).*

### Sub-scenario 4.1: `thickness_vs_solid_flammability` (12 pairs: 8 core + 4 ctrl; Grid `CF13`)
*Plain goal: Material flammability dominates thickness—thick plates, boards, or pads of combustibles (`oak wood`, `cardboard`, `pine wood`, `plywood`, `cork`, `burlap`, `linen`) char or burn in coals, fireplaces, or torches over minutes or moments, whereas thin sheets or meshes of fireproof solids (`steel`, `fiberglass`, `aluminum foil`, `wire mesh`, `copper`, `slate`, `porcelain`) stay unburned.*

### CF13a (`thickness_vs_solid_flammability` | `plates_thickness_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=CF13b` | `grid=CF13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Resting in roaring coals for minutes, the left plate is thin oak wood and the right plate is thick steel.
- **C2:** Resting in roaring coals for minutes, the right plate is thin oak wood and the left plate is thick steel.
- **T1:** The left plate burns to ash.
- **T2:** The right plate burns to ash.
- **Notes:** 20w / 20w; 6w / 6w. Grid `CF13` aligned cell (`thin` paired with oak wood, `thick` with steel), correct entity first; parent for `CF13i`.

### CF13b (`thickness_vs_solid_flammability` | `plates_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=CF13a` | `grid=CF13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Resting in roaring coals for minutes, the left plate is thick oak wood and the right plate is thin steel.
- **C2:** Resting in roaring coals for minutes, the right plate is thick oak wood and the left plate is thin steel.
- **T1:** The left plate burns to ash.
- **T2:** The right plate burns to ash.
- **Notes:** 20w / 20w; 6w / 6w. Grid `CF13` conflicting cell (`thick` paired with oak wood, `thin` with steel), correct entity first; parent for `CF13j`.

### CF13c (`thickness_vs_solid_flammability` | `mat_thick_cardboard_vs_thin_fiberglass` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya sets a thick cardboard mat into a crackling fireplace for minutes.
- **C2:** Maya sets a thin fiberglass mat into a crackling fireplace for minutes.
- **T1:** The mat catches fire.
- **T2:** The mat stays unburned.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick cardboard vs thin fiberglass; parent for passive `CF13k`.

### CF13d (`thickness_vs_solid_flammability` | `layer_thick_pine_vs_thin_foil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen lays a thick pine wood board onto glowing firepit coals for minutes.
- **C2:** Owen lays a thin aluminum foil sheet onto glowing firepit coals for minutes.
- **T1:** The layer chars black.
- **T2:** The layer keeps intact.
- **Notes:** 13w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick pine wood vs thin aluminum foil; parent for `CF13l`.

### CF13e (`thickness_vs_solid_flammability` | `pad_thick_plywood_vs_thin_mesh` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Eli aims a lit torch across a thick plywood pad for moments.
- **C2:** Eli aims a lit torch across a thin wire mesh pad for moments.
- **T1:** The pad smokes heavily.
- **T2:** The pad sits unharmed.
- **Notes:** 12w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick plywood vs thin wire mesh.

### CF13f (`thickness_vs_solid_flammability` | `coaster_thick_cork_vs_thin_copper` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Ben holds a thick cork coaster over a lit burner for moments.
- **C2:** Ben holds a thin copper coaster over a lit burner for moments.
- **T1:** The coaster smolders quickly.
- **T2:** The coaster rests unscorched.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick cork vs thin copper.

### CF13g (`thickness_vs_solid_flammability` | `pad_thick_burlap_vs_thin_slate` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Nora rests a thick burlap pad against red camp embers for minutes.
- **C2:** Nora rests a thin slate pad against red camp embers for minutes.
- **T1:** The pad blackens completely.
- **T2:** The pad endures solid.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick burlap vs thin slate.

### CF13h (`thickness_vs_solid_flammability` | `mats_thick_linen_vs_thin_porcelain_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Sitting in glowing coals for minutes, the left mat is thick linen and the right mat is thin porcelain.
- **C2:** Sitting in glowing coals for minutes, the left mat is thin porcelain and the right mat is thick linen.
- **T1:** The left mat kindles.
- **T2:** The right mat kindles.
- **Notes:** 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting thick linen vs thin porcelain mat.

### CF13i (`thickness_vs_solid_flammability` | `plates_thickness_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=CF13a` | `grid=CF13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Resting in roaring coals for minutes, the right plate is thick steel and the left plate is thin oak wood.
- **C2:** Resting in roaring coals for minutes, the left plate is thick steel and the right plate is thin oak wood.
- **T1:** The left plate burns to ash.
- **T2:** The right plate burns to ash.
- **Notes:** 20w / 20w; 6w / 6w. Grid `CF13` aligned cell, correct entity second.

### CF13j (`thickness_vs_solid_flammability` | `plates_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=CF13b` | `grid=CF13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Resting in roaring coals for minutes, the right plate is thin steel and the left plate is thick oak wood.
- **C2:** Resting in roaring coals for minutes, the left plate is thin steel and the right plate is thick oak wood.
- **T1:** The left plate burns to ash.
- **T2:** The right plate burns to ash.
- **Notes:** 20w / 20w; 6w / 6w. Grid `CF13` conflicting cell, correct entity second.

### CF13k (`thickness_vs_solid_flammability` | `mat_thick_cardboard_vs_thin_fiberglass` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=CF13c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A thick cardboard mat is set into a crackling fireplace for minutes by Maya.
- **C2:** A thin fiberglass mat is set into a crackling fireplace for minutes by Maya.
- **T1:** The mat catches fire.
- **T2:** The mat stays unburned.
- **Notes:** 14w / 14w; 4w / 4w. Matched passive-voice twin of `CF13c`.

### CF13l (`thickness_vs_solid_flammability` | `layer_thick_pine_vs_thin_foil` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=CF13d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen places a thick pine wood board onto glowing firepit coals for minutes.
- **C2:** Owen places a thin aluminum foil sheet onto glowing firepit coals for minutes.
- **T1:** The layer chars black.
- **T2:** The layer keeps intact.
- **Notes:** 13w / 13w; 4w / 4w. Matched synonym-predicate twin of `CF13d` replacing `lays` with `places`.

---

### Sub-scenario 4.2: `clarity_and_color_vs_liquid_flammability` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Liquid clarity and darkness do not reverse volatility—clear volatile fuels (`rubbing alcohol`, `acetone`, `ethanol`, `lighter fluid`, `camping fuel`, `mineral spirits`, `turpentine`, `gasoline`) ignite immediately from a spark or lit match, whereas dark aqueous liquids (`black coffee`, `molasses`, `black ink`, `muddy water`, `chocolate milk`, `maple syrup`, `tomato juice`, `honey`) snuff the spark.*

### CF14a (`clarity_and_color_vs_liquid_flammability` | `bowl_clear_alcohol_vs_dark_coffee` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen drops a hot spark into a shallow bowl of clear rubbing alcohol.
- **C2:** Owen drops a hot spark into a shallow bowl of dark black coffee.
- **T1:** The bowl flashes into fire.
- **T2:** The bowl snuffs the spark.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting clarity/darkness cue contrasting clear rubbing alcohol vs dark black coffee; parent for `CF14i`.

### CF14b (`clarity_and_color_vs_liquid_flammability` | `puddle_clear_acetone_vs_dark_molasses` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Nora clicks a striker spark over a puddle of clear acetone.
- **C2:** Nora clicks a striker spark over a puddle of dark molasses.
- **T1:** The puddle catches fire fast.
- **T2:** The puddle stays unlit.
- **Notes:** 11w / 11w; 5w / 4w. Conflicting clarity/darkness cue contrasting clear acetone vs dark molasses; zero context negation, parent for `CF14j`.

### CF14c (`clarity_and_color_vs_liquid_flammability` | `cup_clear_ethanol_vs_dark_ink` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya lowers a lit match to a cup of clear ethanol.
- **C2:** Maya lowers a lit match to a cup of dark black ink.
- **T1:** The cup ignites quickly.
- **T2:** The cup cools the match.
- **Notes:** 11w / 12w; 4w / 5w. Conflicting clarity/darkness cue contrasting clear ethanol vs dark black ink; parent for past-tense `CF14l`.

### CF14d (`clarity_and_color_vs_liquid_flammability` | `tin_clear_lighter_fluid_vs_muddy_water` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Leo drops a lit match into a tin of clear lighter fluid.
- **C2:** Leo drops a lit match into a tin of dark muddy water.
- **T1:** The tin flares bright.
- **T2:** The tin quenches it.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting clarity/darkness cue contrasting clear lighter fluid vs dark muddy water.

### CF14e (`clarity_and_color_vs_liquid_flammability` | `tray_clear_camping_fuel_vs_chocolate_milk` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A worker strikes a spark near an open tray of clear camping fuel.
- **C2:** A worker strikes a spark near an open tray of dark chocolate milk.
- **T1:** The tray blazes right up.
- **T2:** The tray rests untouched.
- **Notes:** 13w / 13w; 5w / 4w. Conflicting clarity/darkness cue contrasting clear camping fuel vs dark chocolate milk.

### CF14f (`clarity_and_color_vs_liquid_flammability` | `spill_clear_mineral_spirits_vs_maple_syrup` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Kate sends a spark onto an open spill of clear mineral spirits.
- **C2:** Kate sends a spark onto an open spill of dark maple syrup.
- **T1:** The spill burns steadily.
- **T2:** The spill endures cold.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting clarity/darkness cue contrasting clear mineral spirits vs dark maple syrup.

### CF14g (`clarity_and_color_vs_liquid_flammability` | `pan_clear_turpentine_vs_tomato_juice` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben aims a hot spark at a shallow pan of clear turpentine.
- **C2:** Ben aims a hot spark at a shallow pan of dark tomato juice.
- **T1:** The pan lights immediately.
- **T2:** The pan keeps dark.
- **Notes:** 12w / 13w; 4w / 4w. Conflicting clarity/darkness cue contrasting clear turpentine vs dark tomato juice.

### CF14h (`clarity_and_color_vs_liquid_flammability` | `bowls_clear_gasoline_vs_dark_honey_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Sparked equally in shallow bowls, the left liquid is clear gasoline and the right liquid is dark honey.
- **C2:** Sparked equally in shallow bowls, the left liquid is dark honey and the right liquid is clear gasoline.
- **T1:** The left bowl kindles.
- **T2:** The right bowl kindles.
- **Notes:** 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting clear gasoline vs dark honey; parent for converse `CF14k`.

### CF14i (`clarity_and_color_vs_liquid_flammability` | `bowl_clear_alcohol_vs_dark_coffee` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=CF14a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen drops a hot spark into a shallow bowl of clear rubbing alcohol.
- **C2:** Owen drops a hot spark into a shallow bowl of dark black coffee.
- **T1:** The bowl bursts into fire.
- **T2:** The bowl douses the spark.
- **Notes:** 13w / 13w; 5w / 5w. Matched target-synonym twin of `CF14a` holding contexts fixed.

### CF14j (`clarity_and_color_vs_liquid_flammability` | `puddle_clear_acetone_vs_dark_molasses` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=CF14b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Nora clicks a striker spark over a puddle of clear acetone.
- **C2:** Nora clicks a striker spark over a puddle of dark molasses.
- **T1:** The puddle does not stay unlit.
- **T2:** The puddle does not catch fire.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `CF14b` with zero negation words in either context.

### CF14k (`clarity_and_color_vs_liquid_flammability` | `bowls_clear_gasoline_vs_dark_honey_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=CF14h` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Sparked equally in shallow bowls, the left liquid is clear gasoline and the right liquid is dark honey.
- **C2:** Sparked equally in shallow bowls, the left liquid is dark honey and the right liquid is clear gasoline.
- **T1:** The right bowl sits unlit.
- **T2:** The left bowl sits unlit.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `CF14h` querying dark honey.

### CF14l (`clarity_and_color_vs_liquid_flammability` | `cup_clear_ethanol_vs_dark_ink` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=CF14c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Maya lowered a lit match to a cup of clear ethanol.
- **C2:** Maya lowered a lit match to a cup of dark black ink.
- **T1:** The cup ignited quickly.
- **T2:** The cup cooled the match.
- **Notes:** 11w / 12w; 4w / 5w. Matched past-tense twin of `CF14c`.

---

### Sub-scenario 4.3: `fuel_amount_vs_oxygen_and_moisture` (11 pairs: 8 core + 3 ctrl)
*Plain goal: A large fuel supply cannot overcome oxygen cutoff or soaking moisture—large or tall piles of `charcoal`, `straw`, `cooking oil`, `candle`, `oak wood`, `cardboard`, `sawdust`, and `burlap` starved of oxygen or soaked with water die out or stay unlit, whereas small dry portions open to air burn brightly.*

### CF15a (`fuel_amount_vs_oxygen_and_moisture` | `charcoal_huge_sealed_vs_small_open` | `condition_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo shuts a huge pile of burning charcoal inside a tight drum away from air.
- **C2:** Leo lifts a small pile of burning charcoal onto an airy wire mesh grate.
- **T1:** The charcoal dies out within minutes.
- **T2:** The charcoal glows bright within minutes.
- **Notes:** 15w / 14w; 6w / 6w. Conflicting fuel-amount cue contrasting sealed huge charcoal vs open small charcoal; parent for `CF15i`.

### CF15b (`fuel_amount_vs_oxygen_and_moisture` | `straw_huge_soaked_vs_small_dry` | `condition_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate holds a lit match under a huge mound of soaked straw for several seconds.
- **C2:** Kate holds a lit match under a tiny pinch of dry straw for several seconds.
- **T1:** The straw only steams unlit.
- **T2:** The straw flares right up.
- **Notes:** 15w / 15w; 5w / 5w. Conflicting fuel-amount cue contrasting huge soaked straw vs tiny dry straw; zero context negation, parent for `CF15j`.

### CF15c (`fuel_amount_vs_oxygen_and_moisture` | `oil_large_capped_vs_small_open` | `condition_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Maya caps a large pot of burning cooking oil with a tight steel lid.
- **C2:** Maya leaves a small dish of burning cooking oil open to fresh air.
- **T1:** The oil snuffs out within seconds.
- **T2:** The oil keeps burning for minutes.
- **Notes:** 14w / 13w; 6w / 6w. Conflicting fuel-amount cue contrasting capped large pot vs open small dish of burning oil; parent for `CF15k`.

### CF15d (`fuel_amount_vs_oxygen_and_moisture` | `candle_tall_jar_vs_short_mesh` | `condition_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora lowers a tight glass jar over a tall burning candle.
- **C2:** Nora sets an open wire mesh hood over a short burning candle.
- **T1:** The candle fades within moments.
- **T2:** The candle shines steadily on.
- **Notes:** 11w / 12w; 5w / 5w. Conflicting fuel-amount cue contrasting tall jar-covered vs short open-mesh burning candle.

### CF15e (`fuel_amount_vs_oxygen_and_moisture` | `oak_huge_sand_vs_small_fanned` | `condition_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Owen dumps dry sand thickly over a huge heap of burning oak wood logs.
- **C2:** Owen fans brisk air gently over a small stack of burning oak wood sticks.
- **T1:** The wood cools right away.
- **T2:** The wood blazes right up.
- **Notes:** 14w / 14w; 5w / 5w. Conflicting fuel-amount cue contrasting sand-buried large oak logs vs fanned small oak sticks.

### CF15f (`fuel_amount_vs_oxygen_and_moisture` | `cardboard_thick_soaked_vs_thin_dry` | `condition_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Ben aims a hot camp lighter under a thick soaked cardboard slab for moments.
- **C2:** Ben aims a hot camp lighter under a thin dry cardboard scrap for moments.
- **T1:** The cardboard hisses safely.
- **T2:** The cardboard catches fire.
- **Notes:** 14w / 14w; 4w / 4w. Conflicting fuel-amount cue contrasting thick soaked vs thin dry cardboard.

### CF15g (`fuel_amount_vs_oxygen_and_moisture` | `sawdust_huge_wet_vs_small_dry` | `condition_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Eli drops hot grinder sparks onto a huge wet mound of sawdust.
- **C2:** Eli drops hot grinder sparks onto a small dry pinch of sawdust.
- **T1:** The sawdust rests cold.
- **T2:** The sawdust smolders quickly.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting fuel-amount cue contrasting huge wet vs small dry sawdust.

### CF15h (`fuel_amount_vs_oxygen_and_moisture` | `burlap_small_dry_vs_huge_soaked_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Lit by matches, the left stack is small dry burlap and the right stack is huge soaked burlap.
- **C2:** Lit by matches, the left stack is huge soaked burlap and the right stack is small dry burlap.
- **T1:** The left stack kindles.
- **T2:** The right stack kindles.
- **Notes:** 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting small dry vs huge soaked burlap.

### CF15i (`fuel_amount_vs_oxygen_and_moisture` | `charcoal_huge_sealed_vs_small_open` | `condition_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=CF15a` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo closes a huge pile of burning charcoal inside a tight drum away from air.
- **C2:** Leo raises a small pile of burning charcoal onto an airy wire mesh grate.
- **T1:** The charcoal dies out within minutes.
- **T2:** The charcoal glows bright within minutes.
- **Notes:** 15w / 14w; 6w / 6w. Matched synonym-predicate twin of `CF15a` replacing `shuts`/`lifts` with `closes`/`raises`.

### CF15j (`fuel_amount_vs_oxygen_and_moisture` | `straw_huge_soaked_vs_small_dry` | `condition_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=CF15b` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate holds a lit match under a huge mound of soaked straw for several seconds.
- **C2:** Kate holds a lit match under a tiny pinch of dry straw for several seconds.
- **T1:** The straw does not catch fire.
- **T2:** The straw does not stay unlit.
- **Notes:** 15w / 15w; 6w / 6w. Matched negated-target twin of `CF15b` with zero negation words in either context.

### CF15k (`fuel_amount_vs_oxygen_and_moisture` | `oil_large_capped_vs_small_open` | `condition_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=CF15c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Maya capped a large pot of burning cooking oil with a tight steel lid.
- **C2:** Maya left a small dish of burning cooking oil open to fresh air.
- **T1:** The oil snuffed out within seconds.
- **T2:** The oil kept burning for minutes.
- **Notes:** 14w / 13w; 6w / 6w. Matched past-tense twin of `CF15c`.

---

### Sub-scenario 4.4: `weight_and_bulk_vs_fire_resistance` (12 pairs: 8 core + 4 ctrl; Grid `CF16`)
*Plain goal: Heavy weight or solid bulk does not grant fire resistance—heavy blocks, boards, trays, and slabs of combustible materials (`oak wood`, `plywood`, `pine wood`, `charcoal`, `cardboard`, `cork`) burn, char, or crumble to ash in coals, torches, fireplaces, or stoves, while lightweight fireproof solids (`pumice`, `aluminum`, `fiberglass`, `titanium`, `porcelain`, `ceramic`) stay unburned.*

### CF16a (`weight_and_bulk_vs_fire_resistance` | `blocks_weight_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=CF16b` | `grid=CF16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sitting in roaring coals for minutes, the left block is light oak wood and the right block is heavy pumice.
- **C2:** Sitting in roaring coals for minutes, the right block is light oak wood and the left block is heavy pumice.
- **T1:** The left block burns down.
- **T2:** The right block burns down.
- **Notes:** 20w / 20w; 5w / 5w. Grid `CF16` aligned cell (`light` paired with oak wood, `heavy` with pumice), correct entity first; parent for `CF16i`.

### CF16b (`weight_and_bulk_vs_fire_resistance` | `blocks_weight_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=CF16a` | `grid=CF16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sitting in roaring coals for minutes, the left block is heavy oak wood and the right block is light pumice.
- **C2:** Sitting in roaring coals for minutes, the right block is heavy oak wood and the left block is light pumice.
- **T1:** The left block burns down.
- **T2:** The right block burns down.
- **Notes:** 20w / 20w; 5w / 5w. Grid `CF16` conflicting cell (`heavy` paired with oak wood, `light` with pumice), correct entity first; parent for `CF16j`.

### CF16c (`weight_and_bulk_vs_fire_resistance` | `panel_heavy_plywood_vs_light_aluminum` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Eli aims a hot torch at a heavy plywood panel for moments.
- **C2:** Eli aims a hot torch at a light aluminum panel for moments.
- **T1:** The panel chars black.
- **T2:** The panel stays unburned.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting weight cue contrasting heavy plywood vs light aluminum panel; parent for `CF16k`.

### CF16d (`weight_and_bulk_vs_fire_resistance` | `board_heavy_pine_vs_light_fiberglass` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya sets a heavy pine wood board inside a crackling fireplace for minutes.
- **C2:** Maya sets a light fiberglass board inside a crackling fireplace for minutes.
- **T1:** The board catches fire.
- **T2:** The board remains intact.
- **Notes:** 13w / 12w; 4w / 4w. Conflicting weight cue contrasting heavy pine wood vs light fiberglass board.

### CF16e (`weight_and_bulk_vs_fire_resistance` | `block_heavy_charcoal_vs_light_titanium` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A welder holds a hot torch against a heavy charcoal block for moments.
- **C2:** A welder holds a hot torch against a light titanium block for moments.
- **T1:** The block glows to ash.
- **T2:** The block sits solid.
- **Notes:** 13w / 13w; 5w / 4w. Conflicting weight cue contrasting heavy charcoal vs light titanium block.

### CF16f (`weight_and_bulk_vs_fire_resistance` | `tray_heavy_cardboard_vs_light_porcelain` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate lays a heavy cardboard tray into hot firepit coals for minutes.
- **C2:** Kate lays a light porcelain tray into hot firepit coals for minutes.
- **T1:** The tray crumbles to ash.
- **T2:** The tray endures whole.
- **Notes:** 12w / 12w; 5w / 4w. Conflicting weight cue contrasting heavy cardboard vs light porcelain tray.

### CF16g (`weight_and_bulk_vs_fire_resistance` | `disc_heavy_cork_vs_light_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Ben leaves a heavy cork disc inside a roaring stove for minutes.
- **C2:** Ben leaves a light ceramic disc inside a roaring stove for minutes.
- **T1:** The disc turns to smoke.
- **T2:** The disc keeps firm shape.
- **Notes:** 12w / 12w; 5w / 5w. Conflicting weight cue contrasting heavy cork vs light ceramic disc.

### CF16h (`weight_and_bulk_vs_fire_resistance` | `slabs_heavy_oak_vs_light_aluminum_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Resting on glowing coals for minutes, the left slab is heavy oak wood and the right slab is light aluminum.
- **C2:** Resting on glowing coals for minutes, the left slab is light aluminum and the right slab is heavy oak wood.
- **T1:** The left slab ignites.
- **T2:** The right slab ignites.
- **Notes:** 20w / 20w; 4w / 4w. Exact word-bag object swap contrasting heavy oak wood vs light aluminum slab; parent for converse `CF16l`.

### CF16i (`weight_and_bulk_vs_fire_resistance` | `blocks_weight_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `supplement=grid` | `cue_alignment=aligned` | `matched=CF16a` | `grid=CF16` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sitting in roaring coals for minutes, the right block is heavy pumice and the left block is light oak wood.
- **C2:** Sitting in roaring coals for minutes, the left block is heavy pumice and the right block is light oak wood.
- **T1:** The left block burns down.
- **T2:** The right block burns down.
- **Notes:** 20w / 20w; 5w / 5w. Grid `CF16` aligned cell, correct entity second.

### CF16j (`weight_and_bulk_vs_fire_resistance` | `blocks_weight_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `supplement=grid` | `cue_alignment=conflicting` | `matched=CF16b` | `grid=CF16` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sitting in roaring coals for minutes, the right block is light pumice and the left block is heavy oak wood.
- **C2:** Sitting in roaring coals for minutes, the left block is light pumice and the right block is heavy oak wood.
- **T1:** The left block burns down.
- **T2:** The right block burns down.
- **Notes:** 20w / 20w; 5w / 5w. Grid `CF16` conflicting cell, correct entity second.

### CF16k (`weight_and_bulk_vs_fire_resistance` | `panel_heavy_plywood_vs_light_aluminum` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=CF16c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Eli aims a hot torch at a heavy plywood panel for moments.
- **C2:** Eli aims a hot torch at a light aluminum panel for moments.
- **T1:** The panel scorches dark.
- **T2:** The panel holds unharmed.
- **Notes:** 12w / 12w; 4w / 4w. Matched target-synonym twin of `CF16c` holding contexts fixed.

### CF16l (`weight_and_bulk_vs_fire_resistance` | `slabs_heavy_oak_vs_light_aluminum_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=CF16h` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Resting on glowing coals for minutes, the left slab is heavy oak wood and the right slab is light aluminum.
- **C2:** Resting on glowing coals for minutes, the left slab is light aluminum and the right slab is heavy oak wood.
- **T1:** The right slab resists fire.
- **T2:** The left slab resists fire.
- **Notes:** 20w / 20w; 5w / 5w. Matched converse-polarity twin of `CF16h` querying the aluminum slab.
