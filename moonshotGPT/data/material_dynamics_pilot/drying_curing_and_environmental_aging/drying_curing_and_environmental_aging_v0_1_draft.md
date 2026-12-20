# Drying, curing, and environmental aging family draft — v0.1 (166 pairs: 112 core + 54 matched controls; 2 grids)

Design draft for `drying_curing_and_environmental_aging`, Family 4 of 5 planned families in `material_dynamics_pilot` (`flow_pouring_and_clogging`, `mixing_dissolving_and_settling`, `thermal_conduction_and_heat_response`, `drying_curing_and_environmental_aging`, `combustion_charring_and_fire_resistance`).

- **Weighting:** `domain (material_dynamics) -> family (drying_curing_and_environmental_aging) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **air drying, curing, and hardening vs. sealed storage and non-drying oils**, **rusting and moisture corrosion of bare iron/steel vs. corrosion-resistant materials**, **humidity caking, moisture swelling, and warping over time**, and **aging/curing cue dissociations** across everyday materials from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No immediate surface waterproofing/beading** (`material_properties_pilot/permeability_filtration_and_containment`), **no immediate wet-paper/cardboard hand tearing** (`material_properties_pilot/deformability_and_fracture` `DF11`), and **no bare water puddle evaporation** (`physical_interactions_pilot/thermal_interactions` `TH09`).
  - **Avoid oil-based modeling clay** for air-drying hardening scenes; focus on true air-drying and curing materials (`play dough`, `fresh bread`, `white glue`, `mud`, `frosting`, `wet paint`, `nail polish`, `caulk`, `unglazed clay`, `dry plaster`, `concrete`).
- **Scene minimalism & length caps:** Default to **1 material/object + 1 tool/environment** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"`, `"alike"`, or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `drying_curing_and_hardening` | `open_air_drying_vs_sealed_staying_soft`, `air_drying_materials_vs_non_drying_oils`, `cured_waterproof_solids_vs_rewettable_dried_pastes`, `reverse_drying_and_curing_diagnosis` | Drafted | `DC01a–DC04i` | 37 (24 core + 13 ctrl) |
| `rusting_and_moisture_corrosion` | `metal_corrosion_and_tarnish_vs_inert_solids`, `damp_and_salty_exposure_vs_dry_storage`, `oiled_waxed_and_painted_protection_vs_bare_metals`, `reverse_corrosion_diagnosis` | Drafted | `DC05a–DC08i` | 37 (24 core + 13 ctrl) |
| `moisture_swelling_warping_and_uv_aging` | `humid_air_caking_and_moisture_spoilage`, `moisture_swelling_warping_and_hydration`, `sunlight_uv_fading_and_weather_embrittlement`, `reverse_environmental_aging_diagnosis` | Drafted | `DC09a–DC12k` | 45 (32 core + 13 ctrl) |
| `aging_and_curing_dissociation` | `thickness_vs_curing_chemistry`, `heavy_hard_metal_vs_corrosion_resistance`, `stiff_organic_solids_vs_flexible_moisture_stability`, `surface_shine_vs_corrosion_and_tarnish` | Drafted | `DC13a–DC16l` | 47 (32 core + 15 ctrl; 2 grids) |
| **Total** | **16 sub-scenarios drafted** | **Drafted** | **`DC01a–DC16l`** | **166 (112 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (52 base + 2 grid-supplement = 54 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (8 base + 2 grid supplement):** `DC01f↔DC01g`, `DC04f↔DC04g`, `DC05f↔DC05g`, `DC08f↔DC08g`, `DC09h↔DC09i`, `DC12h↔DC12i`, `DC13a↔DC13i`, `DC13b↔DC13j`, `DC16a↔DC16i` *(supplement)*, `DC16b↔DC16j` *(supplement)*
- **`context_voice=passive` (4):** `DC01a↔DC01h`, `DC05a↔DC05h`, `DC09a↔DC09j`, `DC13c↔DC13k`
- **`synonym_predicate` (8):** `DC02a↔DC02g`, `DC03a↔DC03g`, `DC06a↔DC06g`, `DC07a↔DC07g`, `DC10a↔DC10i`, `DC11a↔DC11i`, `DC13d↔DC13l`, `DC15a↔DC15i`
- **`target_synonym` (8):** `DC01b↔DC01i`, `DC04a↔DC04h`, `DC05b↔DC05i`, `DC08a↔DC08h`, `DC09b↔DC09k`, `DC12a↔DC12j`, `DC14a↔DC14i`, `DC16c↔DC16k`
- **`target_form=negated` (8, zero context negation):** `DC02b↔DC02h`, `DC03b↔DC03h`, `DC06b↔DC06h`, `DC07b↔DC07h`, `DC10b↔DC10j`, `DC11b↔DC11j`, `DC14b↔DC14j`, `DC15b↔DC15j`
- **`target_polarity=converse` (8):** `DC02f↔DC02i`, `DC03f↔DC03j`, `DC06f↔DC06i`, `DC07f↔DC07j`, `DC10h↔DC10k`, `DC11h↔DC11l`, `DC14h↔DC14k`, `DC16h↔DC16l`
- **`tense=past` (8):** `DC03c↔DC03i`, `DC04b↔DC04i`, `DC07c↔DC07i`, `DC08b↔DC08i`, `DC11c↔DC11k`, `DC12b↔DC12k`, `DC14c↔DC14l`, `DC15c↔DC15k`
- **Strict 2×2 dissociation grids (2):** `DC13` (`DC13a/b/i/j`, `cue_alignment × mention_order`), `DC16` (`DC16a/b/i/j`, `cue_alignment × mention_order`)

---

## Skill 1: `drying_curing_and_hardening` (`DC01a–DC04i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests how air exposure turns wet or soft coatings, glues, doughs, and pastes (`play dough`, `fresh bread`, `white glue`, `mud`, `frosting`, `wet paint`, `nail polish`, `caulk`) dry and stiffen over hours or days while airtight sealing keeps them soft and non-drying oils (`mineral oil`, `olive oil`, `cooking oil`, `motor oil`, `peanut oil`, `baby oil`) stay wet, plus irreversible cured solids (`nail polish`, `caulk`, `concrete`, `wet paint`, `dry plaster`) vs. re-wettable dried pastes (`frosting`, `mud`, `unglazed clay`, `play dough`), and reverse diagnosis.*

### Sub-scenario 1.1: `open_air_drying_vs_sealed_staying_soft` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Leaving air-drying materials (`play dough`, `fresh bread`, `white glue`, `mud`, `frosting`, `wet paint`) open to air over hours or days causes drying, crusting, or hardening, whereas sealing the same material airtight keeps it soft, damp, or fluid.*

### DC01a (`open_air_drying_vs_sealed_staying_soft` | `tub_play_dough_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya leaves a tub of play dough open on a shelf all afternoon.
- **C2:** Maya leaves a tub of play dough sealed on a shelf all afternoon.
- **T1:** The dough dries hard and brittle.
- **T2:** The dough stays soft and pliable.
- **Notes:** 13w / 13w; 6w / 6w. Household shelf contrast between open vs sealed play dough all afternoon; parent for passive `DC01h`.

### DC01b (`open_air_drying_vs_sealed_staying_soft` | `rack_bread_uncovered_vs_bagged` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A baker leaves a loaf of fresh bread uncovered on a rack for days.
- **C2:** A baker leaves a loaf of fresh bread sealed inside a bag for days.
- **T1:** The loaf turns stale and hard.
- **T2:** The loaf remains soft and fresh.
- **Notes:** 14w / 14w; 6w / 6w. Bakery-rack contrast between uncovered vs sealed fresh bread over days; parent for `DC01i`.

### DC01c (`open_air_drying_vs_sealed_staying_soft` | `bottle_glue_uncapped_vs_capped` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carpenter leaves a bottle of white glue uncapped on a bench for hours.
- **C2:** A carpenter leaves a bottle of white glue capped on a bench for hours.
- **T1:** The glue clogs at the tip.
- **T2:** The glue flows out smoothly.
- **Notes:** 14w / 14w; 6w / 5w. Bench-bottle contrast between uncapped vs capped white glue for hours.

### DC01d (`open_air_drying_vs_sealed_staying_soft` | `jar_mud_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Leo leaves a jar of mud open in dry wind for days.
- **C2:** At camp, Leo leaves a jar of mud sealed in dry wind for days.
- **T1:** The mud cracks into hard clods.
- **T2:** The mud keeps soft and damp.
- **Notes:** 14w / 14w; 6w / 6w. Camp-wind jar contrast between open vs sealed mud over days.

### DC01e (`open_air_drying_vs_sealed_staying_soft` | `bowl_frosting_uncovered_vs_covered` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate leaves a bowl of frosting uncovered on a table all afternoon.
- **C2:** Kate leaves a bowl of frosting covered airtight on a table all afternoon.
- **T1:** The frosting forms a stiff crust.
- **T2:** The frosting holds a smooth sheen.
- **Notes:** 12w / 13w; 6w / 6w. Table-bowl contrast between uncovered vs airtight frosting all afternoon.

### DC01f (`open_air_drying_vs_sealed_staying_soft` | `cans_wet_paint_open_vs_sealed_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left for days, the left can of wet paint sits open and the right can sits sealed.
- **C2:** Left for days, the left can of wet paint sits sealed and the right can sits open.
- **T1:** The left paint crusts over.
- **T2:** The right paint crusts over.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag object swap contrasting open vs sealed wet paint cans; parent for `DC01g`.

### DC01g (`open_air_drying_vs_sealed_staying_soft` | `cans_wet_paint_open_vs_sealed_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=DC01f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left for days, the right can sits sealed and the left can of wet paint sits open.
- **C2:** Left for days, the right can sits open and the left can of wet paint sits sealed.
- **T1:** The left paint crusts over.
- **T2:** The right paint crusts over.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `DC01f`, preserving every word while naming the right can first.

### DC01h (`open_air_drying_vs_sealed_staying_soft` | `tub_play_dough_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=DC01a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A tub of play dough is left open on a shelf all afternoon by Maya.
- **C2:** A tub of play dough is left sealed on a shelf all afternoon by Maya.
- **T1:** The dough dries hard and brittle.
- **T2:** The dough stays soft and pliable.
- **Notes:** 15w / 15w; 6w / 6w. Matched passive-voice twin of `DC01a`.

### DC01i (`open_air_drying_vs_sealed_staying_soft` | `rack_bread_uncovered_vs_bagged` | `enclosure_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=DC01b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A baker leaves a loaf of fresh bread uncovered on a rack for days.
- **C2:** A baker leaves a loaf of fresh bread sealed inside a bag for days.
- **T1:** The loaf grows stale and crusty.
- **T2:** The loaf stays soft inside.
- **Notes:** 14w / 14w; 6w / 5w. Matched target-synonym twin of `DC01b` holding contexts fixed.

---

### Sub-scenario 1.2: `air_drying_materials_vs_non_drying_oils` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Exposed equally to open air, drying coatings and pastes (`wet paint`, `white glue`, `mud`, `caulk`, `frosting`, `nail polish`) dry solid or form firm films, whereas non-drying oils (`mineral oil`, `olive oil`, `cooking oil`, `motor oil`, `peanut oil`, `baby oil`) remain wet and greasy.*

### DC02a (`air_drying_materials_vs_non_drying_oils` | `board_paint_vs_mineral_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Leo brushes a thin coat of wet paint onto a board for hours.
- **C2:** Leo brushes a thin coat of mineral oil onto a board for hours.
- **T1:** The coat dries into a firm film.
- **T2:** The coat stays a slick grease.
- **Notes:** 13w / 13w; 7w / 6w. Workshop-board contrast between wet paint vs mineral oil for hours; parent for `DC02g`.

### DC02b (`air_drying_materials_vs_non_drying_oils` | `card_glue_vs_olive_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora spreads a thin streak of white glue on a card for an hour.
- **C2:** Nora spreads a thin streak of olive oil on a card for an hour.
- **T1:** The streak hardens completely dry.
- **T2:** The streak remains oily and wet.
- **Notes:** 14w / 14w; 5w / 6w. Household card contrast between white glue vs olive oil for an hour; zero context negation, parent for `DC02h`.

### DC02c (`air_drying_materials_vs_non_drying_oils` | `rock_mud_vs_cooking_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen smears a thin patch of mud on a rock in dry sun for hours.
- **C2:** Owen smears a thin patch of cooking oil on a rock in dry sun for hours.
- **T1:** The patch bakes into dry crust.
- **T2:** The patch keeps wet and shiny.
- **Notes:** 15w / 16w; 6w / 6w. Sunny-rock contrast between mud vs cooking oil for hours.

### DC02d (`air_drying_materials_vs_non_drying_oils` | `rail_caulk_vs_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mia squeezes a strip of caulk onto a bench rail for a full day.
- **C2:** Mia squeezes a strip of motor oil onto a bench rail for a full day.
- **T1:** The strip cures firm and solid.
- **T2:** The strip smears wet on touch.
- **Notes:** 14w / 15w; 6w / 6w. Bench-rail contrast between caulk vs motor oil for a full day.

### DC02e (`air_drying_materials_vs_non_drying_oils` | `counter_frosting_vs_peanut_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A cook dabs a smear of frosting onto a counter for hours.
- **C2:** A cook dabs a smear of peanut oil onto a counter for hours.
- **T1:** The smear stiffens into crisp icing.
- **T2:** The smear pools slick and oily.
- **Notes:** 12w / 13w; 6w / 6w. Stand-counter contrast between frosting vs peanut oil for hours.

### DC02f (`air_drying_materials_vs_non_drying_oils` | `tray_drops_polish_vs_baby_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Resting uncovered for minutes on a tray, the left drop is nail polish and the right drop is baby oil.
- **C2:** Resting uncovered for minutes on a tray, the left drop is baby oil and the right drop is nail polish.
- **T1:** The left drop sets solid.
- **T2:** The right drop sets solid.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag object swap contrasting nail polish vs baby oil; parent for converse `DC02i`.

### DC02g (`air_drying_materials_vs_non_drying_oils` | `board_paint_vs_mineral_oil` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DC02a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Leo spreads a thin coat of wet paint onto a board for hours.
- **C2:** Leo spreads a thin coat of mineral oil onto a board for hours.
- **T1:** The coat dries into a firm film.
- **T2:** The coat stays a slick grease.
- **Notes:** 13w / 13w; 7w / 6w. Matched synonym-predicate twin of `DC02a` replacing `brushes` with `spreads`.

### DC02h (`air_drying_materials_vs_non_drying_oils` | `card_glue_vs_olive_oil` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DC02b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora spreads a thin streak of white glue on a card for an hour.
- **C2:** Nora spreads a thin streak of olive oil on a card for an hour.
- **T1:** The streak does not stay wet.
- **T2:** The streak does not dry hard.
- **Notes:** 14w / 14w; 6w / 6w. Matched negated-target twin of `DC02b` with zero negation words in either context.

### DC02i (`air_drying_materials_vs_non_drying_oils` | `tray_drops_polish_vs_baby_oil_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DC02f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Resting uncovered for minutes on a tray, the left drop is nail polish and the right drop is baby oil.
- **C2:** Resting uncovered for minutes on a tray, the left drop is baby oil and the right drop is nail polish.
- **T1:** The right drop stays liquid.
- **T2:** The left drop stays liquid.
- **Notes:** 20w / 20w; 5w / 5w. Matched converse-polarity twin of `DC02f` querying the liquid drop.

---

### Sub-scenario 1.3: `cured_waterproof_solids_vs_rewettable_dried_pastes` (10 pairs: 6 core + 4 ctrl)
*Plain goal: When splashed or soaked with water, irreversibly cured coatings and binders (`nail polish`, `caulk`, `concrete`, `wet paint`, `dry plaster`) hold firm intact, whereas dried reversible pastes (`frosting`, `mud`, `unglazed clay`, `play dough`) turn soft or mushy again.*

### DC03a (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rinse_nail_polish_vs_frosting` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora rinses a dried coat of nail polish under warm water.
- **C2:** Nora rinses a dried coat of frosting under warm water.
- **T1:** The coat stays hard and intact.
- **T2:** The coat turns soft and runny.
- **Notes:** 11w / 10w; 6w / 6w. Warm-water rinse contrast between dried nail polish vs dried frosting; parent for `DC03g`.

### DC03b (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rain_caulk_vs_mud` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Steady rain soaks a cured bead of caulk on a porch step.
- **C2:** Steady rain soaks a dried lump of mud on a porch step.
- **T1:** The surface holds firm throughout.
- **T2:** The surface breaks down to mush.
- **Notes:** 12w / 12w; 5w / 6w. Rainwater contrast between cured caulk vs dried mud; zero context negation, parent for `DC03h`.

### DC03c (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `tub_concrete_vs_clay` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker submerges a cured block of concrete in a tub of water.
- **C2:** A worker submerges a dried block of unglazed clay in a tub of water.
- **T1:** The block remains completely rigid.
- **T2:** The block softens into paste.
- **Notes:** 13w / 14w; 5w / 5w. Water-tub contrast between cured concrete vs dried unglazed clay; parent for past-tense `DC03i`.

### DC03d (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `sign_paint_vs_play_dough` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Zara splashes water over a dried coat of wet paint on a sign.
- **C2:** Zara splashes water over a dried lump of play dough on a sign.
- **T1:** The layer keeps a crisp finish.
- **T2:** The layer forms a slimy paste.
- **Notes:** 13w / 13w; 6w / 6w. Sign-splash contrast between dried wet paint vs dried play dough.

### DC03e (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `hose_plaster_vs_mud` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A wash hose sprays a cured chunk of dry plaster on a curb.
- **C2:** A wash hose sprays a dried chunk of mud on a curb.
- **T1:** The chunk resists the spray intact.
- **T2:** The chunk washes away muddy.
- **Notes:** 13w / 12w; 6w / 5w. Curb-hose contrast between cured dry plaster vs dried mud.

### DC03f (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `lumps_caulk_vs_play_dough_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaking equally in rainwater, the left dry lump is cured caulk and the right dry lump is dried play dough.
- **C2:** Soaking equally in rainwater, the left dry lump is dried play dough and the right dry lump is cured caulk.
- **T1:** The left lump endures intact.
- **T2:** The right lump endures intact.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag object swap contrasting cured caulk vs dried play dough; parent for converse `DC03j`.

### DC03g (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rinse_nail_polish_vs_frosting` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DC03a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora washes a dried coat of nail polish under warm water.
- **C2:** Nora washes a dried coat of frosting under warm water.
- **T1:** The coat stays hard and intact.
- **T2:** The coat turns soft and runny.
- **Notes:** 11w / 10w; 6w / 6w. Matched synonym-predicate twin of `DC03a` replacing `rinses` with `washes`.

### DC03h (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rain_caulk_vs_mud` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DC03b` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Steady rain soaks a cured bead of caulk on a porch step.
- **C2:** Steady rain soaks a dried lump of mud on a porch step.
- **T1:** The surface does not soften.
- **T2:** The surface does not hold firm.
- **Notes:** 12w / 12w; 5w / 6w. Matched negated-target twin of `DC03b` with zero negation words in either context.

### DC03i (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `tub_concrete_vs_clay` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=DC03c` | `matter_class=porous_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker submerged a cured block of concrete in a tub of water.
- **C2:** A worker submerged a dried block of unglazed clay in a tub of water.
- **T1:** The block remained completely rigid.
- **T2:** The block softened into paste.
- **Notes:** 13w / 14w; 5w / 5w. Matched past-tense twin of `DC03c`.

### DC03j (`cured_waterproof_solids_vs_rewettable_dried_pastes` | `lumps_caulk_vs_play_dough_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DC03f` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaking equally in rainwater, the left dry lump is cured caulk and the right dry lump is dried play dough.
- **C2:** Soaking equally in rainwater, the left dry lump is dried play dough and the right dry lump is cured caulk.
- **T1:** The right lump softens fast.
- **T2:** The left lump softens fast.
- **Notes:** 20w / 20w; 5w / 5w. Matched converse-polarity twin of `DC03f` querying the softening lump.

---

### Sub-scenario 1.4: `reverse_drying_and_curing_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a material hardens in air vs. stays soft, dries into a film vs. stays oily, or holds firm in water vs. turns mushy diagnoses open vs. sealed storage, curing behavior, or the hidden material (`white glue` vs `mineral oil`, `caulk` vs `mud`, `nail polish`).*

### DC04a (`reverse_drying_and_curing_diagnosis` | `play_dough_open_vs_sealed_reverse` | `outcome_swap__enclosure_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Left all afternoon in a tub, play dough turns hard and cracked.
- **C2:** Left all afternoon in a tub, play dough stays soft and pliable.
- **T1:** The tub sat open all afternoon.
- **T2:** The tub stayed sealed all afternoon.
- **Notes:** 12w / 12w; 6w / 6w. Reverse tub-storage diagnosis from play dough hardness; parent for `DC04h`.

### DC04b (`reverse_drying_and_curing_diagnosis` | `coat_glue_vs_mineral_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Brushed on a board for hours, a clear coat dries into a firm film.
- **C2:** Brushed on a board for hours, a clear coat stays wet and slick.
- **T1:** The brush uses white glue.
- **T2:** The brush uses mineral oil.
- **Notes:** 14w / 13w; 5w / 5w. Reverse drying-coat diagnosis contrasting white glue vs mineral oil; parent for past-tense `DC04i`.

### DC04c (`reverse_drying_and_curing_diagnosis` | `step_caulk_vs_mud_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaked by rain on a step, a dry lump holds firm intact.
- **C2:** Soaked by rain on a step, a dry lump turns back into soft mush.
- **T1:** The step carries cured caulk.
- **T2:** The step carries dried mud.
- **Notes:** 12w / 14w; 5w / 5w. Reverse rainwater-lump diagnosis contrasting cured caulk vs dried mud.

### DC04d (`reverse_drying_and_curing_diagnosis` | `smear_curing_vs_nondrying_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Left uncovered on a table for hours, a thin smear hardens completely dry.
- **C2:** Left uncovered on a table for hours, a thin smear remains slick and oily.
- **T1:** The coating hardens in open air.
- **T2:** The coating resists hardening.
- **Notes:** 13w / 14w; 6w / 4w. Reverse curing-property diagnosis for an anonymous coating.

### DC04e (`reverse_drying_and_curing_diagnosis` | `bread_open_vs_wrapped_reverse` | `outcome_swap__enclosure_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Left on a rack for days, a loaf of fresh bread turns hard and crusty.
- **C2:** Left on a rack for days, a loaf of fresh bread keeps soft inside.
- **T1:** The loaf faces dry open air.
- **T2:** The loaf rests inside tight wrap.
- **Notes:** 15w / 14w; 6w / 6w. Reverse bread-storage diagnosis from stale crust vs soft crumb.

### DC04f (`reverse_drying_and_curing_diagnosis` | `coats_nail_polish_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Rinsed equally under warm water, the left dried coat stays hard and the right dried coat turns runny.
- **C2:** Rinsed equally under warm water, the left dried coat turns runny and the right dried coat stays hard.
- **T1:** The left coat is nail polish.
- **T2:** The right coat is nail polish.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag object swap diagnosing which coat is nail polish; parent for `DC04g`.

### DC04g (`reverse_drying_and_curing_diagnosis` | `coats_nail_polish_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=DC04f` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Rinsed equally under warm water, the right dried coat turns runny and the left dried coat stays hard.
- **C2:** Rinsed equally under warm water, the right dried coat stays hard and the left dried coat turns runny.
- **T1:** The left coat is nail polish.
- **T2:** The right coat is nail polish.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `DC04f`, preserving every word while naming the runny coat first.

### DC04h (`reverse_drying_and_curing_diagnosis` | `play_dough_open_vs_sealed_reverse` | `outcome_swap__enclosure_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=DC04a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Left all afternoon in a tub, play dough turns hard and cracked.
- **C2:** Left all afternoon in a tub, play dough stays soft and pliable.
- **T1:** The tub remained uncovered all afternoon.
- **T2:** The tub kept shut all afternoon.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym twin of `DC04a` holding contexts fixed.

### DC04i (`reverse_drying_and_curing_diagnosis` | `coat_glue_vs_mineral_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=DC04b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Brushed on a board for hours, a clear coat dried into a firm film.
- **C2:** Brushed on a board for hours, a clear coat stayed wet and slick.
- **T1:** The brush used white glue.
- **T2:** The brush used mineral oil.
- **Notes:** 14w / 13w; 5w / 5w. Matched past-tense twin of `DC04b`.

---

## Skill 2: `rusting_and_moisture_corrosion` (`DC05a–DC08i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests slow moisture-driven rusting and tarnishing across everyday metals (`steel`, `iron`, `copper`, `brass`, `aluminum`)—bare `iron` and `steel` form flaky orange rust while `copper` develops dull green patina and `brass` darkens with tarnish in rain, damp air, or coastal mist over weeks or months, whereas inert solids (`aluminum`, `glass`, `hard plastic`, `silicone`, `rubber`, `ceramic`), dry indoor storage, and oiled, waxed, or coated surfaces (`motor oil`, `soft wax`, `nail polish`, `mineral oil`, `cooking oil`) stay clean and bright, plus reverse corrosion diagnosis.*

### Sub-scenario 2.1: `metal_corrosion_and_tarnish_vs_inert_solids` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Exposed equally to steady rain, coastal mist, or damp air over days, weeks, or months, bare `steel` and `iron` rust, `copper` builds dull green patina, and `brass` darkens with tarnish, while `aluminum`, `glass`, `hard plastic`, `silicone`, `rubber`, and `ceramic` stay free of rust or tarnish.*

### DC05a (`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolt_steel_vs_aluminum` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya leaves a steel bolt outside in steady rain for weeks.
- **C2:** Maya leaves an aluminum bolt outside in steady rain for weeks.
- **T1:** The bolt forms flaky orange rust.
- **T2:** The bolt stays free of rust.
- **Notes:** 11w / 11w; 6w / 6w. Outdoor rain contrast between steel vs aluminum bolt; parent for passive `DC05h`.

### DC05b (`metal_corrosion_and_tarnish_vs_inert_solids` | `mist_plate_copper_vs_glass` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen leaves a bright copper plate in coastal mist for months.
- **C2:** Owen leaves a glass plate in coastal mist for months.
- **T1:** The plate develops dull green patina.
- **T2:** The plate keeps its bright finish.
- **Notes:** 11w / 10w; 6w / 6w. Coastal-mist contrast between copper vs glass plate; parent for `DC05i`.

### DC05c (`metal_corrosion_and_tarnish_vs_inert_solids` | `air_chain_iron_vs_plastic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker leaves a bare iron chain in damp air for days.
- **C2:** A worker leaves a hard plastic chain in damp air for days.
- **T1:** The chain builds rough orange rust.
- **T2:** The chain remains completely smooth.
- **Notes:** 12w / 12w; 6w / 5w. Damp-air contrast between bare iron vs hard plastic chain.

### DC05d (`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_whistle_brass_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mia leaves a bright brass whistle in rainy weather for weeks.
- **C2:** Mia leaves a silicone whistle in rainy weather for weeks.
- **T1:** The whistle darkens with tarnish.
- **T2:** The whistle holds its clean look.
- **Notes:** 11w / 10w; 5w / 6w. Rainy-weather contrast between brass vs silicone whistle.

### DC05e (`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_ring_iron_vs_rubber` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A vendor leaves a bare iron ring in steady rain for weeks.
- **C2:** A vendor leaves a rubber ring in steady rain for weeks.
- **T1:** The ring crusts with brown rust.
- **T2:** The ring sits smooth and clean.
- **Notes:** 12w / 11w; 6w / 6w. Street-rain contrast between bare iron vs rubber ring.

### DC05f (`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolts_iron_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Soaked equally by rain for weeks, the left bolt is bare iron and the right bolt is ceramic.
- **C2:** Soaked equally by rain for weeks, the left bolt is ceramic and the right bolt is bare iron.
- **T1:** The left bolt turns rusty.
- **T2:** The right bolt turns rusty.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting bare iron vs ceramic bolt; parent for `DC05g`.

### DC05g (`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolts_iron_vs_ceramic_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=DC05f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Soaked equally by rain for weeks, the right bolt is ceramic and the left bolt is bare iron.
- **C2:** Soaked equally by rain for weeks, the right bolt is bare iron and the left bolt is ceramic.
- **T1:** The left bolt turns rusty.
- **T2:** The right bolt turns rusty.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `DC05f`, preserving every word while naming ceramic first.

### DC05h (`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolt_steel_vs_aluminum` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=DC05a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A steel bolt is left outside in steady rain for weeks by Maya.
- **C2:** An aluminum bolt is left outside in steady rain for weeks by Maya.
- **T1:** The bolt forms flaky orange rust.
- **T2:** The bolt stays free of rust.
- **Notes:** 13w / 13w; 6w / 6w. Matched passive-voice twin of `DC05a`.

### DC05i (`metal_corrosion_and_tarnish_vs_inert_solids` | `mist_plate_copper_vs_glass` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=DC05b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen leaves a bright copper plate in coastal mist for months.
- **C2:** Owen leaves a glass plate in coastal mist for months.
- **T1:** The plate builds green patina.
- **T2:** The plate stays bright and clean.
- **Notes:** 11w / 10w; 5w / 6w. Matched target-synonym twin of `DC05b` holding contexts fixed.

---

### Sub-scenario 2.2: `damp_and_salty_exposure_vs_dry_storage` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Holding bare `steel`, `brass`, `copper`, or `iron` fixed, exposure to wet grass, outdoor rain, coastal salt spray, damp mist, or a wet sink causes rust or tarnish over days to months, whereas dry indoor storage keeps the metal bright and smooth.*

### DC06a (`damp_and_salty_exposure_vs_dry_storage` | `wrench_grass_vs_drawer` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Leo leaves a bare steel wrench in wet grass for a full week.
- **C2:** Leo stores a bare steel wrench in a dry drawer for a full week.
- **T1:** The wrench turns rough with rust.
- **T2:** The wrench stays bright and smooth.
- **Notes:** 13w / 14w; 6w / 6w. Wet-grass vs dry-drawer contrast on a bare steel wrench; parent for `DC06g`.

### DC06b (`damp_and_salty_exposure_vs_dry_storage` | `latch_rain_vs_dry_box` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Nora leaves a bright brass latch in outdoor rain for weeks.
- **C2:** Nora leaves a bright brass latch in a dry box for weeks.
- **T1:** The latch dulls with dark tarnish.
- **T2:** The latch keeps its bright gleam.
- **Notes:** 11w / 12w; 6w / 6w. Rain vs dry-box contrast on a brass latch; zero context negation, parent for `DC06h`.

### DC06c (`damp_and_salty_exposure_vs_dry_storage` | `tag_salt_spray_vs_shelf` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A rider leaves a bare copper tag in coastal salt spray for months.
- **C2:** A rider stores a bare copper tag on a dry shelf for months.
- **T1:** The tag develops greenish patina.
- **T2:** The tag remains shiny and bright.
- **Notes:** 13w / 13w; 5w / 6w. Coastal salt-spray vs dry-shelf contrast on a copper tag.

### DC06d (`damp_and_salty_exposure_vs_dry_storage` | `hinge_damp_locker_vs_cabinet` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate leaves a bare iron hinge in a damp locker for weeks.
- **C2:** Kate keeps a bare iron hinge in a dry cabinet for weeks.
- **T1:** The hinge builds flaky rust.
- **T2:** The hinge holds its smooth finish.
- **Notes:** 12w / 12w; 5w / 6w. Damp-locker vs dry-cabinet contrast on an iron hinge.

### DC06e (`damp_and_salty_exposure_vs_dry_storage` | `knife_wet_sink_vs_rack` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli leaves a bare steel knife in a wet sink for days.
- **C2:** Eli sets a bare steel knife on a dry rack for days.
- **T1:** The blade forms orange spots.
- **T2:** The blade sits clean and bright.
- **Notes:** 12w / 12w; 5w / 6w. Wet-sink vs dry-rack contrast on a bare steel knife.

### DC06f (`damp_and_salty_exposure_vs_dry_storage` | `nails_mist_vs_dry_air_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** For weeks, the left bare iron nail sits in damp mist and the right nail sits in dry air.
- **C2:** For weeks, the left bare iron nail sits in dry air and the right nail sits in damp mist.
- **T1:** The left nail rusts steadily.
- **T2:** The right nail rusts steadily.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag object swap contrasting damp mist vs dry air on iron nails; parent for converse `DC06i`.

### DC06g (`damp_and_salty_exposure_vs_dry_storage` | `wrench_grass_vs_drawer` | `environment_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DC06a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Leo sets a bare steel wrench in wet grass for a full week.
- **C2:** Leo puts a bare steel wrench in a dry drawer for a full week.
- **T1:** The wrench turns rough with rust.
- **T2:** The wrench stays bright and smooth.
- **Notes:** 13w / 14w; 6w / 6w. Matched synonym-predicate twin of `DC06a` replacing `leaves`/`stores` with `sets`/`puts`.

### DC06h (`damp_and_salty_exposure_vs_dry_storage` | `latch_rain_vs_dry_box` | `environment_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DC06b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Nora leaves a bright brass latch in outdoor rain for weeks.
- **C2:** Nora leaves a bright brass latch in a dry box for weeks.
- **T1:** The latch does not stay bright.
- **T2:** The latch does not tarnish dark.
- **Notes:** 11w / 12w; 6w / 6w. Matched negated-target twin of `DC06b` with zero negation words in either context.

### DC06i (`damp_and_salty_exposure_vs_dry_storage` | `nails_mist_vs_dry_air_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DC06f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** For weeks, the left bare iron nail sits in damp mist and the right nail sits in dry air.
- **C2:** For weeks, the left bare iron nail sits in dry air and the right nail sits in damp mist.
- **T1:** The right nail stays clean longer.
- **T2:** The left nail stays clean longer.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `DC06f` querying the clean nail.

---

### Sub-scenario 2.3: `oiled_waxed_and_painted_protection_vs_bare_metals` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Rubbing or coating bare `iron`, `copper`, `brass`, or `steel` with `motor oil`, `soft wax`, `nail polish`, `mineral oil`, or `cooking oil` blocks moisture and oxygen so the metal stays clean and bright, whereas bare metal left exposed in rain or mist rusts or tarnishes.*

### DC07a (`oiled_waxed_and_painted_protection_vs_bare_metals` | `blade_bare_vs_motor_oil` | `coating_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker leaves a plain bare iron blade in rain for weeks.
- **C2:** A worker leaves an iron blade coated with motor oil in rain for weeks.
- **T1:** The blade builds flaky rust.
- **T2:** The blade stays smooth and clean.
- **Notes:** 12w / 14w; 5w / 6w. Rainy-weather blade contrast between bare iron vs motor-oiled iron; parent for `DC07g`.

### DC07b (`oiled_waxed_and_painted_protection_vs_bare_metals` | `strip_bare_vs_soft_wax` | `coating_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A camper leaves a plain bare copper strip in damp mist for weeks.
- **C2:** A camper rubs soft wax on a copper strip in damp mist for weeks.
- **T1:** The strip develops dull patina.
- **T2:** The strip keeps its bright finish.
- **Notes:** 13w / 14w; 5w / 6w. Damp-mist copper contrast between bare vs soft-waxed copper; zero context negation, parent for `DC07h`.

### DC07c (`oiled_waxed_and_painted_protection_vs_bare_metals` | `knob_bare_vs_nail_polish` | `coating_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Kate leaves a plain bare brass knob out in rain for weeks.
- **C2:** Kate coats a brass knob with nail polish out in rain for weeks.
- **T1:** The knob turns dark and dull.
- **T2:** The knob holds its bright shine.
- **Notes:** 12w / 13w; 6w / 6w. Outdoor-rain brass contrast between bare vs nail-polish-coated knob; parent for past-tense `DC07i`.

### DC07d (`oiled_waxed_and_painted_protection_vs_bare_metals` | `tool_bare_vs_mineral_oil` | `coating_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Ben stores a plain bare steel tool in a damp shed for weeks.
- **C2:** Ben wipes a steel tool with mineral oil in a damp shed for weeks.
- **T1:** The tool forms orange rust.
- **T2:** The tool remains clean and smooth.
- **Notes:** 13w / 14w; 5w / 6w. Damp-shed steel contrast between bare vs mineral-oiled tool.

### DC07e (`oiled_waxed_and_painted_protection_vs_bare_metals` | `chain_bare_vs_cooking_oil` | `coating_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Omar leaves a bare iron chain in street rain for weeks.
- **C2:** Omar coats an iron chain with cooking oil in street rain for weeks.
- **T1:** The chain crusts with rough rust.
- **T2:** The chain sits smooth and clean.
- **Notes:** 11w / 13w; 6w / 6w. Rainy-street iron contrast between bare vs cooking-oiled chain.

### DC07f (`oiled_waxed_and_painted_protection_vs_bare_metals` | `rails_bare_vs_wax_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Out in steady rain for weeks, the left steel rail is bare and the right rail wears soft wax.
- **C2:** Out in steady rain for weeks, the left steel rail wears soft wax and the right rail is bare.
- **T1:** The left rail grows rusty.
- **T2:** The right rail grows rusty.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag object swap contrasting bare vs waxed steel rails; parent for converse `DC07j`.

### DC07g (`oiled_waxed_and_painted_protection_vs_bare_metals` | `blade_bare_vs_motor_oil` | `coating_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DC07a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker sets a plain bare iron blade in rain for weeks.
- **C2:** A worker sets an iron blade coated with motor oil in rain for weeks.
- **T1:** The blade builds flaky rust.
- **T2:** The blade stays smooth and clean.
- **Notes:** 12w / 14w; 5w / 6w. Matched synonym-predicate twin of `DC07a` replacing `leaves` with `sets`.

### DC07h (`oiled_waxed_and_painted_protection_vs_bare_metals` | `strip_bare_vs_soft_wax` | `coating_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DC07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** A camper leaves a plain bare copper strip in damp mist for weeks.
- **C2:** A camper rubs soft wax on a copper strip in damp mist for weeks.
- **T1:** The strip does not stay shiny.
- **T2:** The strip does not build patina.
- **Notes:** 13w / 14w; 6w / 6w. Matched negated-target twin of `DC07b` with zero negation words in either context.

### DC07i (`oiled_waxed_and_painted_protection_vs_bare_metals` | `knob_bare_vs_nail_polish` | `coating_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=DC07c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Kate left a plain bare brass knob out in rain for weeks.
- **C2:** Kate coated a brass knob with nail polish out in rain for weeks.
- **T1:** The knob turned dark and dull.
- **T2:** The knob held its bright shine.
- **Notes:** 12w / 13w; 6w / 6w. Matched past-tense twin of `DC07c`.

### DC07j (`oiled_waxed_and_painted_protection_vs_bare_metals` | `rails_bare_vs_wax_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DC07f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Out in steady rain for weeks, the left steel rail is bare and the right rail wears soft wax.
- **C2:** Out in steady rain for weeks, the left steel rail wears soft wax and the right rail is bare.
- **T1:** The right rail stays clean longer.
- **T2:** The left rail stays clean longer.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `DC07f` querying the clean rail.

---

### Sub-scenario 2.4: `reverse_corrosion_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing flaky orange rust, green patina, or dark tarnish vs. a clean finish diagnoses bare `iron`/`steel` vs. `hard plastic`, `copper` vs. `glass`, damp vs. dry storage, moisture corrosion susceptibility, or bare metal vs. waxed protection.*

### DC08a (`reverse_corrosion_diagnosis` | `chain_iron_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Left outdoors in rain for weeks, a fence chain turns orange and flaky.
- **C2:** Left outdoors in rain for weeks, a fence chain stays smooth and clean.
- **T1:** The chain uses bare iron.
- **T2:** The chain uses hard plastic.
- **Notes:** 13w / 13w; 5w / 5w. Reverse outdoor-chain diagnosis contrasting bare iron vs hard plastic; parent for `DC08h`.

### DC08b (`reverse_corrosion_diagnosis` | `saw_damp_vs_dry_reverse` | `outcome_swap__environment_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stored for a month, a bare steel saw builds thick orange rust.
- **C2:** Stored for a month, a bare steel saw stays bright and smooth.
- **T1:** The saw sits in damp air.
- **T2:** The saw sits in dry air.
- **Notes:** 12w / 12w; 6w / 6w. Reverse storage-humidity diagnosis on a bare steel saw; parent for past-tense `DC08i`.

### DC08c (`reverse_corrosion_diagnosis` | `strip_copper_vs_glass_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Left in coastal mist for months, a roof strip turns dull green.
- **C2:** Left in coastal mist for months, a roof strip stays clear and unchanged.
- **T1:** The strip consists of copper.
- **T2:** The strip consists of glass.
- **Notes:** 12w / 13w; 5w / 5w. Reverse coastal-patina diagnosis contrasting copper vs glass.

### DC08d (`reverse_corrosion_diagnosis` | `hook_corrosion_vs_resistant_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=anonymous_substance` | `setting=playground_sport`)
- **C1:** Left in damp outdoor air for weeks, a bare hook crusts with orange flakes.
- **C2:** Left in damp outdoor air for weeks, a bare hook stays completely clean.
- **T1:** The material corrodes in moisture.
- **T2:** The material resists moisture.
- **Notes:** 14w / 13w; 5w / 4w. Reverse moisture-corrosion diagnosis for an anonymous hook.

### DC08e (`reverse_corrosion_diagnosis` | `latch_bare_vs_wax_reverse` | `outcome_swap__coating_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Left in rain for weeks, a brass latch turns dark and dull.
- **C2:** Left in rain for weeks, a brass latch keeps its bright shine.
- **T1:** The latch faces bare rain.
- **T2:** The latch wears soft wax.
- **Notes:** 12w / 12w; 5w / 5w. Reverse protective-wax diagnosis on an outdoor brass latch.

### DC08f (`reverse_corrosion_diagnosis` | `bolts_steel_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaked equally in rain for weeks, the left bolt forms orange rust and the right bolt stays clean.
- **C2:** Soaked equally in rain for weeks, the left bolt stays clean and the right bolt forms orange rust.
- **T1:** The left bolt is bare steel.
- **T2:** The right bolt is bare steel.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag object swap diagnosing which bolt is bare steel; parent for `DC08g`.

### DC08g (`reverse_corrosion_diagnosis` | `bolts_steel_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=DC08f` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaked equally in rain for weeks, the right bolt stays clean and the left bolt forms orange rust.
- **C2:** Soaked equally in rain for weeks, the right bolt forms orange rust and the left bolt stays clean.
- **T1:** The left bolt is bare steel.
- **T2:** The right bolt is bare steel.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `DC08f`, preserving every word while naming the clean bolt first.

### DC08h (`reverse_corrosion_diagnosis` | `chain_iron_vs_plastic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=DC08a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Left outdoors in rain for weeks, a fence chain turns orange and flaky.
- **C2:** Left outdoors in rain for weeks, a fence chain stays smooth and clean.
- **T1:** The chain is made of bare iron.
- **T2:** The chain is made of hard plastic.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym twin of `DC08a` holding contexts fixed.

### DC08i (`reverse_corrosion_diagnosis` | `saw_damp_vs_dry_reverse` | `outcome_swap__environment_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=DC08b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stored for a month, a bare steel saw built thick orange rust.
- **C2:** Stored for a month, a bare steel saw stayed bright and smooth.
- **T1:** The saw sat in damp air.
- **T2:** The saw sat in dry air.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense twin of `DC08b`.

---

## Skill 3: `moisture_swelling_warping_and_uv_aging` (`DC09a–DC12k`, 4 sub-scenarios, 45 pairs: 32 core + 13 ctrl)

*Plain definition: Tests three broad environmental-aging mechanisms over hours, days, weeks, or months—ambient humidity uptake causing caking or collapse across hygroscopic salts, sugars, and powders (`cotton candy`, `brown sugar`, `table salt`, `baking soda`, `instant coffee`, `granulated sugar`, `drink mix`, `bath salts`), dimensional moisture warping and hydration across organic/fibrous solids and dried grains (`oak wood`, `cardboard`, `paper`, `leather`, `dried beans`, `dry pasta`, `dry rice`), and sunlight/UV fading and embrittlement across polymers and organic fibers (`rubber`, `canvas`, `paper`, `cotton cloth`, `leather`, `hard plastic`, `vinyl tarp`, `cardboard`), plus broad reverse diagnosis across all three mechanisms.*

### Sub-scenario 3.1: `humid_air_caking_and_moisture_spoilage` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Left open in humid air over hours to weeks, hygroscopic salts, sugars, confections, and dry powders cake, clump, or collapse sticky, whereas sealed containers or inert mineral/plastic grains stay loose and free-flowing.*

### DC09a (`humid_air_caking_and_moisture_spoilage` | `dish_cotton_candy_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Maya leaves a dish of cotton candy open in humid summer air for an hour.
- **C2:** Maya leaves a dish of cotton candy sealed in humid summer air for an hour.
- **T1:** The candy collapses sticky.
- **T2:** The candy stays fluffy.
- **Notes:** 15w / 15w; 4w / 4w. Humid-air contrast between open vs sealed cotton candy; parent for passive `DC09j`.

### DC09b (`humid_air_caking_and_moisture_spoilage` | `jar_brown_sugar_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah leaves a jar of brown sugar open in humid air for days.
- **C2:** Noah leaves a jar of brown sugar sealed in humid air for days.
- **T1:** The sugar cakes hard.
- **T2:** The sugar remains crumbly.
- **Notes:** 13w / 13w; 4w / 4w. Humid-air jar contrast between open vs sealed brown sugar; parent for `DC09k`.

### DC09c (`humid_air_caking_and_moisture_spoilage` | `shaker_table_salt_open_vs_capped` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A cook leaves a shaker of table salt open in humid coastal air for weeks.
- **C2:** A cook leaves a shaker of table salt capped in humid coastal air for weeks.
- **T1:** The salt clumps together.
- **T2:** The salt pours freely.
- **Notes:** 15w / 15w; 4w / 4w. Coastal-air shaker contrast between open vs capped table salt.

### DC09d (`humid_air_caking_and_moisture_spoilage` | `box_baking_soda_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker leaves a box of baking soda open in a damp basement for weeks.
- **C2:** A worker leaves a box of baking soda sealed in a damp basement for weeks.
- **T1:** The powder hardens lumpy.
- **T2:** The powder keeps loose.
- **Notes:** 15w / 15w; 4w / 4w. Damp-basement contrast between open vs sealed baking soda.

### DC09e (`humid_air_caking_and_moisture_spoilage` | `tin_instant_coffee_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Leo leaves a tin of instant coffee open in humid air for days.
- **C2:** At camp, Leo leaves a tin of instant coffee sealed in humid air for days.
- **T1:** The granules stick solid.
- **T2:** The granules shake free.
- **Notes:** 15w / 15w; 4w / 4w. Camp-tin contrast between open vs sealed instant coffee.

### DC09f (`humid_air_caking_and_moisture_spoilage` | `bowl_sugar_vs_dry_sand_humid` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora leaves a bowl of granulated sugar open in steamy air for days.
- **C2:** Nora leaves a bowl of dry sand open in steamy air for days.
- **T1:** The grains lump tight.
- **T2:** The grains roll loose.
- **Notes:** 13w / 13w; 4w / 4w. Steamy-air contrast between granulated sugar vs dry sand.

### DC09g (`humid_air_caking_and_moisture_spoilage` | `pouch_drink_mix_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate leaves a pouch of drink mix open in a damp locker for weeks.
- **C2:** Kate leaves a pouch of drink mix sealed in a damp locker for weeks.
- **T1:** The mix turns chunky.
- **T2:** The mix flows smoothly.
- **Notes:** 14w / 14w; 4w / 4w. Damp-locker contrast between open vs sealed drink mix.

### DC09h (`humid_air_caking_and_moisture_spoilage` | `bowls_bath_salts_vs_gravel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left open in humid air for weeks, the left bowl holds bath salts and the right bowl holds gravel.
- **C2:** Left open in humid air for weeks, the left bowl holds gravel and the right bowl holds bath salts.
- **T1:** The left bowl solidifies.
- **T2:** The right bowl solidifies.
- **Notes:** 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting bath salts vs gravel in humid air; parent for `DC09i`.

### DC09i (`humid_air_caking_and_moisture_spoilage` | `bowls_bath_salts_vs_gravel_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=DC09h` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left open in humid air for weeks, the right bowl holds gravel and the left bowl holds bath salts.
- **C2:** Left open in humid air for weeks, the right bowl holds bath salts and the left bowl holds gravel.
- **T1:** The left bowl solidifies.
- **T2:** The right bowl solidifies.
- **Notes:** 19w / 19w; 4w / 4w. Strict mention-order twin of `DC09h`, preserving every word while naming the right bowl first.

### DC09j (`humid_air_caking_and_moisture_spoilage` | `dish_cotton_candy_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=DC09a` | `matter_class=granular` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** A dish of cotton candy is left open in humid summer air for an hour by Maya.
- **C2:** A dish of cotton candy is left sealed in humid summer air for an hour by Maya.
- **T1:** The candy collapses sticky.
- **T2:** The candy stays fluffy.
- **Notes:** 17w / 17w; 4w / 4w. Matched passive-voice twin of `DC09a`.

### DC09k (`humid_air_caking_and_moisture_spoilage` | `jar_brown_sugar_open_vs_sealed` | `enclosure_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=DC09b` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Noah leaves a jar of brown sugar open in humid air for days.
- **C2:** Noah leaves a jar of brown sugar sealed in humid air for days.
- **T1:** The sugar clumps hard.
- **T2:** The sugar stays loose.
- **Notes:** 13w / 13w; 4w / 4w. Matched target-synonym twin of `DC09b` holding contexts fixed.

---

### Sub-scenario 3.2: `moisture_swelling_warping_and_hydration` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Across days or weeks in damp air—or hours soaking in water—organic and fibrous materials (`oak wood`, `cardboard`, `paper`, `leather`, `dried beans`, `dry pasta`, `dry rice`) swell, curl, warp, shrink, or plump soft, whereas moisture-stable solids (`hard plastic`, `glass`, `vinyl tarp`, `silicone`, `gravel`, `plastic beads`, `granite`, `aluminum`) keep their shape and firmness.*

### DC10a (`moisture_swelling_warping_and_hydration` | `door_oak_wood_vs_plastic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carpenter leaves an unfinished oak wood door in a damp shed for weeks.
- **C2:** A carpenter leaves a hard plastic door in a damp shed for weeks.
- **T1:** The door jams in its frame.
- **T2:** The door swings in its frame.
- **Notes:** 14w / 13w; 6w / 6w. Damp-shed contrast between unfinished oak wood vs hard plastic door; parent for `DC10i`.

### DC10b (`moisture_swelling_warping_and_hydration` | `panel_cardboard_vs_glass` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo leaves a flat cardboard panel on a damp porch for days.
- **C2:** Leo leaves a flat glass panel on a damp porch for days.
- **T1:** The panel curls along the edge.
- **T2:** The panel lies flat and smooth.
- **Notes:** 12w / 12w; 6w / 6w. Damp-porch contrast between cardboard vs glass panel; zero context negation, parent for `DC10j`.

### DC10c (`moisture_swelling_warping_and_hydration` | `poster_paper_vs_vinyl_tarp` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A clerk hangs a flat paper poster in humid rain mist for days.
- **C2:** A clerk hangs a vinyl tarp poster in humid rain mist for days.
- **T1:** The poster ripples unevenly.
- **T2:** The poster stays smooth.
- **Notes:** 13w / 13w; 4w / 4w. Rain-mist contrast between paper vs vinyl tarp poster.

### DC10d (`moisture_swelling_warping_and_hydration` | `strap_leather_vs_silicone` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen soaks a leather strap in rainwater and dries it outside.
- **C2:** Owen soaks a silicone strap in rainwater and dries it outside.
- **T1:** The strap shrinks tight.
- **T2:** The strap keeps its size.
- **Notes:** 11w / 11w; 4w / 5w. Wet-dry contrast between leather vs silicone strap.

### DC10e (`moisture_swelling_warping_and_hydration` | `bowl_beans_vs_gravel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora soaks a bowl of dried beans in water for hours.
- **C2:** Nora soaks a bowl of gravel in water for hours.
- **T1:** The pieces swell soft.
- **T2:** The pieces remain hard.
- **Notes:** 11w / 10w; 4w / 4w. Water-soak contrast between dried beans vs gravel.

### DC10f (`moisture_swelling_warping_and_hydration` | `cup_pasta_vs_beads` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A cook soaks a cup of dry pasta in water for hours.
- **C2:** A cook soaks a cup of plastic beads in water for hours.
- **T1:** The pieces soften and bend.
- **T2:** The pieces hold stiff shape.
- **Notes:** 12w / 12w; 5w / 5w. Water-soak contrast between dry pasta vs plastic beads.

### DC10g (`moisture_swelling_warping_and_hydration` | `mug_rice_vs_granite` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Zara soaks a mug of dry rice in water for hours.
- **C2:** Zara soaks a mug of granite chips in water for hours.
- **T1:** The grains puff up soft.
- **T2:** The grains sit small and firm.
- **Notes:** 11w / 11w; 5w / 6w. Water-soak contrast between dry rice vs granite chips.

### DC10h (`moisture_swelling_warping_and_hydration` | `planks_oak_wood_vs_aluminum_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left in damp air for weeks, the left plank is oak wood and the right plank is aluminum.
- **C2:** Left in damp air for weeks, the left plank is aluminum and the right plank is oak wood.
- **T1:** The left plank warps.
- **T2:** The right plank warps.
- **Notes:** 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting oak wood vs aluminum plank; parent for converse `DC10k`.

### DC10i (`moisture_swelling_warping_and_hydration` | `door_oak_wood_vs_plastic` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DC10a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carpenter keeps an unfinished oak wood door in a damp shed for weeks.
- **C2:** A carpenter keeps a hard plastic door in a damp shed for weeks.
- **T1:** The door jams in its frame.
- **T2:** The door swings in its frame.
- **Notes:** 14w / 13w; 6w / 6w. Matched synonym-predicate twin of `DC10a` replacing `leaves` with `keeps`.

### DC10j (`moisture_swelling_warping_and_hydration` | `panel_cardboard_vs_glass` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DC10b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo leaves a flat cardboard panel on a damp porch for days.
- **C2:** Leo leaves a flat glass panel on a damp porch for days.
- **T1:** The panel does not stay flat.
- **T2:** The panel does not curl up.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `DC10b` with zero negation words in either context.

### DC10k (`moisture_swelling_warping_and_hydration` | `planks_oak_wood_vs_aluminum_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DC10h` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left in damp air for weeks, the left plank is oak wood and the right plank is aluminum.
- **C2:** Left in damp air for weeks, the left plank is aluminum and the right plank is oak wood.
- **T1:** The right plank stays flat.
- **T2:** The left plank stays flat.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `DC10h` querying the flat plank.

---

### Sub-scenario 3.3: `sunlight_uv_fading_and_weather_embrittlement` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Over months or years of harsh direct sunlight and weather, `rubber`, dyed `canvas`, `paper`, dyed `cotton cloth`, `leather`, `hard plastic`, `vinyl tarp`, and `cardboard` fade, yellow, stiffen, or crack, whereas shaded dark storage or UV-stable solids (`ceramic`, `steel`, `glass`) keep their color and toughness.*

### DC11a (`sunlight_uv_fading_and_weather_embrittlement` | `band_rubber_sun_vs_drawer` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo leaves a rubber band on a sunny windowsill for months.
- **C2:** Leo leaves a rubber band in a dark drawer for months.
- **T1:** The band turns brittle.
- **T2:** The band stays stretchy.
- **Notes:** 11w / 11w; 4w / 4w. Sunny-windowsill vs dark-drawer contrast on rubber band; parent for `DC11i`.

### DC11b (`sunlight_uv_fading_and_weather_embrittlement` | `sign_canvas_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Harsh summer sun beats on a dyed canvas sign for months.
- **C2:** Harsh summer sun beats on a glazed ceramic sign for months.
- **T1:** The sign fades pale.
- **T2:** The sign keeps bright color.
- **Notes:** 11w / 11w; 4w / 5w. Outdoor sun contrast between dyed canvas vs glazed ceramic sign; zero context negation, parent for `DC11j`.

### DC11c (`sunlight_uv_fading_and_weather_embrittlement` | `chart_paper_sun_vs_cabinet` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker hangs a white paper chart in harsh window sun for months.
- **C2:** A worker stores a white paper chart in a dark cabinet for months.
- **T1:** The sheet dulls yellow.
- **T2:** The sheet remains crisp white.
- **Notes:** 13w / 13w; 4w / 5w. Window-sun vs dark-cabinet contrast on white paper chart; parent for past-tense `DC11k`.

### DC11d (`sunlight_uv_fading_and_weather_embrittlement` | `sign_cloth_sun_vs_shade` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A vendor hangs a dyed cotton cloth sign in harsh outdoor sun for months.
- **C2:** A vendor hangs a dyed cotton cloth sign in deep indoor shade for months.
- **T1:** The sign bleaches pale.
- **T2:** The sign holds deep color.
- **Notes:** 14w / 14w; 4w / 5w. Outdoor sun vs indoor shade contrast on dyed cotton cloth sign.

### DC11e (`sunlight_uv_fading_and_weather_embrittlement` | `strap_leather_sun_vs_pack` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Priya leaves a bare leather strap on a sunny rock for months.
- **C2:** Priya keeps a bare leather strap inside a shaded pack for months.
- **T1:** The strap dries stiff and cracked.
- **T2:** The strap feels soft and supple.
- **Notes:** 12w / 12w; 6w / 6w. Sunny-rock vs shaded-pack contrast on bare leather strap.

### DC11f (`sunlight_uv_fading_and_weather_embrittlement` | `bucket_plastic_vs_steel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Jude leaves a hard plastic bucket in blazing outdoor sun for years.
- **C2:** Jude leaves a steel bucket in blazing outdoor sun for years.
- **T1:** The bucket weakens and splits.
- **T2:** The bucket endures solid.
- **Notes:** 12w / 11w; 5w / 4w. Multi-year sun contrast between hard plastic vs steel bucket.

### DC11g (`sunlight_uv_fading_and_weather_embrittlement` | `tarp_vinyl_sun_vs_shed` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A crew leaves a vinyl tarp in blazing outdoor sun for months.
- **C2:** A crew leaves a vinyl tarp in a dark shed for months.
- **T1:** The tarp cracks along folds.
- **T2:** The tarp lasts smooth and tough.
- **Notes:** 12w / 12w; 5w / 6w. Outdoor sun vs dark shed contrast on vinyl tarp.

### DC11h (`sunlight_uv_fading_and_weather_embrittlement` | `panels_cardboard_vs_glass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left in harsh sun for months, the left panel is cardboard and the right panel is glass.
- **C2:** Left in harsh sun for months, the left panel is glass and the right panel is cardboard.
- **T1:** The left panel discolors.
- **T2:** The right panel discolors.
- **Notes:** 17w / 17w; 4w / 4w. Exact word-bag object swap contrasting cardboard vs glass in harsh sun; parent for converse `DC11l`.

### DC11i (`sunlight_uv_fading_and_weather_embrittlement` | `band_rubber_sun_vs_drawer` | `environment_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=DC11a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo keeps a rubber band on a sunny windowsill for months.
- **C2:** Leo keeps a rubber band in a dark drawer for months.
- **T1:** The band turns brittle.
- **T2:** The band stays stretchy.
- **Notes:** 11w / 11w; 4w / 4w. Matched synonym-predicate twin of `DC11a` replacing `leaves` with `keeps`.

### DC11j (`sunlight_uv_fading_and_weather_embrittlement` | `sign_canvas_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=DC11b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Harsh summer sun beats on a dyed canvas sign for months.
- **C2:** Harsh summer sun beats on a glazed ceramic sign for months.
- **T1:** The sign does not keep color.
- **T2:** The sign does not fade pale.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `DC11b` with zero negation words in either context.

### DC11k (`sunlight_uv_fading_and_weather_embrittlement` | `chart_paper_sun_vs_cabinet` | `environment_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=DC11c` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker hung a white paper chart in harsh window sun for months.
- **C2:** A worker stored a white paper chart in a dark cabinet for months.
- **T1:** The sheet dulled yellow.
- **T2:** The sheet remained crisp white.
- **Notes:** 13w / 13w; 4w / 5w. Matched past-tense twin of `DC11c`.

### DC11l (`sunlight_uv_fading_and_weather_embrittlement` | `panels_cardboard_vs_glass_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=DC11h` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left in harsh sun for months, the left panel is cardboard and the right panel is glass.
- **C2:** Left in harsh sun for months, the left panel is glass and the right panel is cardboard.
- **T1:** The right panel stays clear longer.
- **T2:** The left panel stays clear longer.
- **Notes:** 17w / 17w; 6w / 6w. Matched converse-polarity twin of `DC11h` querying the clear glass panel.

---

### Sub-scenario 3.4: `reverse_environmental_aging_diagnosis` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Observing caked powder after humid air, swollen or warped panels and soaked beans, or faded and brittle items after months diagnoses either the aging exposure (`sun` vs `shade`, open vs lidded jar, ambient dampness uptake) or the hidden material (`oak wood` vs `aluminum`, `canvas` vs `ceramic`, `dried beans` vs `gravel`, `baking soda` vs `dry sand`, `rubber`).*

### DC12a (`reverse_environmental_aging_diagnosis` | `strap_sun_vs_shade_reverse` | `outcome_swap__environment_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** After months by a window, a rubber strap turns brittle and snaps.
- **C2:** After months by a window, a rubber strap stays soft and stretches.
- **T1:** The strap sits in harsh sun.
- **T2:** The strap sits in deep shade.
- **Notes:** 12w / 12w; 6w / 6w. Reverse sunlight-embrittlement diagnosis on a rubber strap; parent for `DC12j`.

### DC12b (`reverse_environmental_aging_diagnosis` | `panel_wood_vs_aluminum_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** After damp weeks in a shed, a flat door panel swells tight and warps.
- **C2:** After damp weeks in a shed, a flat door panel stays flat and straight.
- **T1:** The panel consists of oak wood.
- **T2:** The panel consists of aluminum.
- **Notes:** 14w / 14w; 6w / 5w. Reverse damp-shed panel diagnosis contrasting oak wood vs aluminum; parent for past-tense `DC12k`.

### DC12c (`reverse_environmental_aging_diagnosis` | `salt_lid_presence_reverse` | `outcome_swap__enclosure_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stored for weeks in humid air, a jar of table salt cakes into hard lumps.
- **C2:** Stored for weeks in humid air, a jar of table salt stays loose and fine.
- **T1:** The jar lacks a lid.
- **T2:** The jar wears a lid.
- **Notes:** 15w / 15w; 5w / 5w. Reverse humid-air salt caking diagnosis for open vs lidded storage.

### DC12d (`reverse_environmental_aging_diagnosis` | `sign_canvas_vs_ceramic_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After months in harsh outdoor sun, a bright sign fades pale and worn.
- **C2:** After months in harsh outdoor sun, a bright sign keeps its bright color.
- **T1:** The sign uses dyed canvas.
- **T2:** The sign uses ceramic.
- **Notes:** 13w / 13w; 5w / 4w. Reverse sun-fading diagnosis contrasting dyed canvas vs ceramic.

### DC12e (`reverse_environmental_aging_diagnosis` | `bowl_beans_vs_gravel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Soaked in a bowl of water for hours, small dry pieces swell plump and soft.
- **C2:** Soaked in a bowl of water for hours, small dry pieces stay small and hard.
- **T1:** The bowl holds dried beans.
- **T2:** The bowl holds gravel.
- **Notes:** 15w / 15w; 5w / 4w. Reverse water-soaking hydration diagnosis contrasting dried beans vs gravel.

### DC12f (`reverse_environmental_aging_diagnosis` | `dish_baking_soda_vs_sand_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=granular` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Left open in a dish in humid air for weeks, white grains clump solid.
- **C2:** Left open in a dish in humid air for weeks, white grains stay loose and dry.
- **T1:** The dish carries baking soda.
- **T2:** The dish carries dry sand.
- **Notes:** 14w / 16w; 5w / 5w. Reverse humid-air caking diagnosis contrasting baking soda vs dry sand.

### DC12g (`reverse_environmental_aging_diagnosis` | `sheet_damp_uptake_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=street_transit`)
- **C1:** After days on a damp porch, a flat sheet curls and ripples.
- **C2:** After days on a damp porch, a flat sheet remains flat and even.
- **T1:** The sheet absorbs ambient dampness.
- **T2:** The sheet resists ambient dampness.
- **Notes:** 12w / 13w; 5w / 5w. Reverse damp-warping property diagnosis for an anonymous sheet.

### DC12h (`reverse_environmental_aging_diagnosis` | `strips_rubber_sun_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Left in harsh sun for months, the left strip turns brittle and the right strip stays flexible.
- **C2:** Left in harsh sun for months, the left strip stays flexible and the right strip turns brittle.
- **T1:** The left strip is rubber.
- **T2:** The right strip is rubber.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag object swap diagnosing which strip is rubber; parent for `DC12i`.

### DC12i (`reverse_environmental_aging_diagnosis` | `strips_rubber_sun_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=DC12h` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Left in harsh sun for months, the right strip stays flexible and the left strip turns brittle.
- **C2:** Left in harsh sun for months, the right strip turns brittle and the left strip stays flexible.
- **T1:** The left strip is rubber.
- **T2:** The right strip is rubber.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `DC12h`, preserving every word while naming the flexible strip first.

### DC12j (`reverse_environmental_aging_diagnosis` | `strap_sun_vs_shade_reverse` | `outcome_swap__environment_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=DC12a` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** After months by a window, a rubber strap turns brittle and snaps.
- **C2:** After months by a window, a rubber strap stays soft and stretches.
- **T1:** The strap faces direct sun.
- **T2:** The strap rests in shade.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym twin of `DC12a` holding contexts fixed.

### DC12k (`reverse_environmental_aging_diagnosis` | `panel_wood_vs_aluminum_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=DC12b` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** After damp weeks in a shed, a flat door panel swelled tight and warped.
- **C2:** After damp weeks in a shed, a flat door panel stayed flat and straight.
- **T1:** The panel consisted of oak wood.
- **T2:** The panel consisted of aluminum.
- **Notes:** 14w / 14w; 6w / 5w. Matched past-tense twin of `DC12b`.

---

## Skill 4: `aging_and_curing_dissociation` (`DC13a–DC16l`, 4 sub-scenarios, 47 pairs: 32 core + 15 ctrl; 2 grids)

*Plain definition: Tests curing, corrosion, and moisture-aging laws when surface cues conflict with material chemistry—coat thickness vs. curing chemistry (`DC13`, strict 2×2 grid), weight and hardness vs. corrosion resistance (`DC14`), initial stiffness vs. moisture warping and hydration (`DC15`), and surface polish vs. corrosion and tarnish (`DC16`, strict 2×2 grid), across a diverse pool including metals, woods/fibers, curing binders, and minerals/synthetics.*

### Sub-scenario 4.1: `thickness_vs_curing_chemistry` (12 pairs: 8 core + 4 ctrl; Grid `DC13`)
*Plain goal: Curing and drying chemistry dominates coat thickness—thick coats of curing binders (`wet paint`, `epoxy`, `wood glue`, `varnish`, `shellac`, `wet mortar`, `caulk`) cure firm or solid in open air, while thin coats of non-drying oils (`mineral oil`, `olive oil`, `baby oil`, `cooking oil`, `motor oil`, `peanut oil`) stay wet and oily.*

### DC13a (`thickness_vs_curing_chemistry` | `coats_thickness_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=DC13b` | `grid=DC13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sitting open for days, the left coat is thin wet paint and the right coat is thick mineral oil.
- **C2:** Sitting open for days, the right coat is thin wet paint and the left coat is thick mineral oil.
- **T1:** The left coat dries hard.
- **T2:** The right coat dries hard.
- **Notes:** 19w / 19w; 5w / 5w. Grid `DC13` aligned cell (`thin` paired with drying wet paint, `thick` with non-drying mineral oil), correct entity first; parent for `DC13i`.

### DC13b (`thickness_vs_curing_chemistry` | `coats_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=DC13a` | `grid=DC13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sitting open for days, the left coat is thick wet paint and the right coat is thin mineral oil.
- **C2:** Sitting open for days, the right coat is thick wet paint and the left coat is thin mineral oil.
- **T1:** The left coat dries hard.
- **T2:** The right coat dries hard.
- **Notes:** 19w / 19w; 5w / 5w. Grid `DC13` conflicting cell (`thick` paired with drying wet paint, `thin` with non-drying mineral oil), correct entity first; parent for `DC13j`.

### DC13c (`thickness_vs_curing_chemistry` | `tile_thick_epoxy_vs_thin_olive_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya spreads a thick coat of epoxy on a tile for hours.
- **C2:** Maya spreads a thin coat of olive oil on a tile for hours.
- **T1:** The coat cures solid.
- **T2:** The coat stays oily.
- **Notes:** 12w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick epoxy vs thin olive oil; parent for passive `DC13k`.

### DC13d (`thickness_vs_curing_chemistry` | `board_thick_wood_glue_vs_thin_baby_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo brushes a thick layer of wood glue onto a board for hours.
- **C2:** Leo brushes a thin layer of baby oil onto a board for hours.
- **T1:** The layer hardens firm.
- **T2:** The layer remains wet.
- **Notes:** 13w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick wood glue vs thin baby oil; parent for `DC13l`.

### DC13e (`thickness_vs_curing_chemistry` | `bench_thick_varnish_vs_thin_cooking_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate applies a thick coat of varnish to a bench for a full day.
- **C2:** Kate applies a thin coat of cooking oil to a bench for a full day.
- **T1:** The film sets glossy.
- **T2:** The film smears slick.
- **Notes:** 14w / 15w; 4w / 4w. Conflicting thickness cue contrasting thick varnish vs thin cooking oil.

### DC13f (`thickness_vs_curing_chemistry` | `sign_thick_shellac_vs_thin_motor_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A painter coats a sign with thick shellac for hours.
- **C2:** A painter coats a sign with thin motor oil for hours.
- **T1:** The glaze stiffens crisp.
- **T2:** The glaze keeps greasy.
- **Notes:** 10w / 11w; 4w / 4w. Conflicting thickness cue contrasting thick shellac vs thin motor oil.

### DC13g (`thickness_vs_curing_chemistry` | `brick_thick_mortar_vs_thin_peanut_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora trowels a thick patch of wet mortar onto a brick for a full day.
- **C2:** Nora trowels a thin patch of peanut oil onto a brick for a full day.
- **T1:** The patch turns rigid.
- **T2:** The patch sits oily.
- **Notes:** 15w / 15w; 4w / 4w. Conflicting thickness cue contrasting thick wet mortar vs thin peanut oil.

### DC13h (`thickness_vs_curing_chemistry` | `beads_thick_caulk_vs_thin_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Sitting open for days, the left bead is thick caulk and the right bead is thin mineral oil.
- **C2:** Sitting open for days, the left bead is thin mineral oil and the right bead is thick caulk.
- **T1:** The left bead firms up.
- **T2:** The right bead firms up.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting thick caulk vs thin mineral oil.

### DC13i (`thickness_vs_curing_chemistry` | `coats_thickness_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=DC13a` | `grid=DC13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sitting open for days, the right coat is thick mineral oil and the left coat is thin wet paint.
- **C2:** Sitting open for days, the left coat is thick mineral oil and the right coat is thin wet paint.
- **T1:** The left coat dries hard.
- **T2:** The right coat dries hard.
- **Notes:** 19w / 19w; 5w / 5w. Grid `DC13` aligned cell, correct entity second.

### DC13j (`thickness_vs_curing_chemistry` | `coats_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=DC13b` | `grid=DC13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Sitting open for days, the right coat is thin mineral oil and the left coat is thick wet paint.
- **C2:** Sitting open for days, the left coat is thin mineral oil and the right coat is thick wet paint.
- **T1:** The left coat dries hard.
- **T2:** The right coat dries hard.
- **Notes:** 19w / 19w; 5w / 5w. Grid `DC13` conflicting cell, correct entity second.

### DC13k (`thickness_vs_curing_chemistry` | `tile_thick_epoxy_vs_thin_olive_oil` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=DC13c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A thick coat of epoxy is spread on a tile for hours by Maya.
- **C2:** A thin coat of olive oil is spread on a tile for hours by Maya.
- **T1:** The coat cures solid.
- **T2:** The coat stays oily.
- **Notes:** 14w / 15w; 4w / 4w. Matched passive-voice twin of `DC13c`.

### DC13l (`thickness_vs_curing_chemistry` | `board_thick_wood_glue_vs_thin_baby_oil` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=DC13d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Leo spreads a thick layer of wood glue onto a board for hours.
- **C2:** Leo spreads a thin layer of baby oil onto a board for hours.
- **T1:** The layer hardens firm.
- **T2:** The layer remains wet.
- **Notes:** 13w / 13w; 4w / 4w. Matched synonym-predicate twin of `DC13d` replacing `brushes` with `spreads`.

---

### Sub-scenario 4.2: `heavy_hard_metal_vs_corrosion_resistance` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Heavy weight and mechanical hardness do not prevent outdoor moisture corrosion—heavy `cast iron`, `steel`, `iron`, `bronze`, `brass`, and `silver` still rust or tarnish in rain or coastal mist, whereas light or soft materials (`aluminum`, `silicone`, `titanium`, `acrylic`, `rubber`, `fiberglass`, `porcelain`, `gold`) stay clean.*

### DC14a (`heavy_hard_metal_vs_corrosion_resistance` | `bolt_heavy_cast_iron_vs_light_aluminum` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya leaves a heavy cast iron bolt in outdoor rain for weeks.
- **C2:** Maya leaves a light aluminum bolt in outdoor rain for weeks.
- **T1:** The bolt turns rough with rust.
- **T2:** The bolt stays free of rust.
- **Notes:** 12w / 11w; 6w / 6w. Conflicting weight cue contrasting heavy cast iron vs light aluminum bolt; parent for `DC14i`.

### DC14b (`heavy_hard_metal_vs_corrosion_resistance` | `ring_heavy_steel_vs_soft_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen leaves a heavy steel ring in steady rain for weeks.
- **C2:** Owen leaves a soft silicone ring in steady rain for weeks.
- **T1:** The ring builds flaky rust.
- **T2:** The ring remains smooth.
- **Notes:** 11w / 11w; 5w / 4w. Conflicting weight cue contrasting heavy steel vs soft silicone ring; zero context negation, parent for `DC14j`.

### DC14c (`heavy_hard_metal_vs_corrosion_resistance` | `chain_heavy_iron_vs_light_titanium` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker leaves a heavy iron chain in damp air for weeks.
- **C2:** A worker leaves a light titanium chain in damp air for weeks.
- **T1:** The chain forms orange rust.
- **T2:** The chain keeps clean.
- **Notes:** 12w / 12w; 5w / 4w. Conflicting weight cue contrasting heavy iron vs light titanium chain; parent for past-tense `DC14l`.

### DC14d (`heavy_hard_metal_vs_corrosion_resistance` | `plaque_heavy_bronze_vs_light_acrylic` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Mia leaves a heavy bronze plaque in coastal mist for months.
- **C2:** Mia leaves a light acrylic plaque in coastal mist for months.
- **T1:** The plaque develops green patina.
- **T2:** The plaque holds clear finish.
- **Notes:** 11w / 11w; 5w / 5w. Conflicting weight cue contrasting heavy bronze vs light acrylic plaque.

### DC14e (`heavy_hard_metal_vs_corrosion_resistance` | `knob_hard_brass_vs_soft_rubber` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A vendor leaves a hard brass knob in rainy air for weeks.
- **C2:** A vendor leaves a soft rubber knob in rainy air for weeks.
- **T1:** The knob darkens with tarnish.
- **T2:** The knob sits clean.
- **Notes:** 12w / 12w; 5w / 4w. Conflicting hardness cue contrasting hard brass vs soft rubber knob.

### DC14f (`heavy_hard_metal_vs_corrosion_resistance` | `latch_heavy_cast_iron_vs_light_fiberglass` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eli leaves a heavy cast iron latch in wet weather for weeks.
- **C2:** Eli leaves a light fiberglass latch in wet weather for weeks.
- **T1:** The latch crusts with rust.
- **T2:** The latch endures smooth.
- **Notes:** 12w / 11w; 5w / 4w. Conflicting weight cue contrasting heavy cast iron vs light fiberglass latch.

### DC14g (`heavy_hard_metal_vs_corrosion_resistance` | `clasp_hard_silver_vs_light_porcelain` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Priya leaves a hard silver clasp in damp air for months.
- **C2:** Priya leaves a light porcelain clasp in damp air for months.
- **T1:** The clasp dulls dark.
- **T2:** The clasp shines bright.
- **Notes:** 11w / 11w; 4w / 4w. Conflicting hardness cue contrasting hard silver vs light porcelain clasp.

### DC14h (`heavy_hard_metal_vs_corrosion_resistance` | `bolts_heavy_iron_vs_light_gold_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Left in outdoor rain for weeks, the left bolt is heavy iron and the right bolt is light gold.
- **C2:** Left in outdoor rain for weeks, the left bolt is light gold and the right bolt is heavy iron.
- **T1:** The left bolt corrodes.
- **T2:** The right bolt corrodes.
- **Notes:** 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting heavy iron vs light gold bolt; parent for converse `DC14k`.

### DC14i (`heavy_hard_metal_vs_corrosion_resistance` | `bolt_heavy_cast_iron_vs_light_aluminum` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=DC14a` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya leaves a heavy cast iron bolt in outdoor rain for weeks.
- **C2:** Maya leaves a light aluminum bolt in outdoor rain for weeks.
- **T1:** The bolt builds flaky rust.
- **T2:** The bolt remains clean.
- **Notes:** 12w / 11w; 5w / 4w. Matched target-synonym twin of `DC14a` holding contexts fixed.

### DC14j (`heavy_hard_metal_vs_corrosion_resistance` | `ring_heavy_steel_vs_soft_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=DC14b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen leaves a heavy steel ring in steady rain for weeks.
- **C2:** Owen leaves a soft silicone ring in steady rain for weeks.
- **T1:** The ring does not stay smooth.
- **T2:** The ring does not form rust.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `DC14b` with zero negation words in either context.

### DC14k (`heavy_hard_metal_vs_corrosion_resistance` | `bolts_heavy_iron_vs_light_gold_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=DC14h` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Left in outdoor rain for weeks, the left bolt is heavy iron and the right bolt is light gold.
- **C2:** Left in outdoor rain for weeks, the left bolt is light gold and the right bolt is heavy iron.
- **T1:** The right bolt stays clean.
- **T2:** The left bolt stays clean.
- **Notes:** 19w / 19w; 5w / 5w. Matched converse-polarity twin of `DC14h` querying the clean bolt.

### DC14l (`heavy_hard_metal_vs_corrosion_resistance` | `chain_heavy_iron_vs_light_titanium` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=DC14c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker left a heavy iron chain in damp air for weeks.
- **C2:** A worker left a light titanium chain in damp air for weeks.
- **T1:** The chain formed orange rust.
- **T2:** The chain kept clean.
- **Notes:** 12w / 12w; 5w / 4w. Matched past-tense twin of `DC14c`.

---

### Sub-scenario 4.3: `stiff_organic_solids_vs_flexible_moisture_stability` (11 pairs: 8 core + 3 ctrl)
*Plain goal: Initial stiffness or thickness does not stop moisture warping or hydration—thick stiff `cardboard`, `oak wood`, `plywood`, `bamboo`, `pine wood`, `paper`, `dry pasta`, and `dried beans` swell, curl, warp, or soften in damp air or water, while thin flexible `vinyl tarp`, `silicone`, `fiberglass`, `rubber`, `aluminum`, `plastic wrap`, and `nylon` keep their shape.*

### DC15a (`stiff_organic_solids_vs_flexible_moisture_stability` | `sheet_thick_cardboard_vs_thin_tarp` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo leaves a thick cardboard sheet on a damp porch for days.
- **C2:** Leo leaves a thin vinyl tarp sheet on a damp porch for days.
- **T1:** The sheet curls out of flat.
- **T2:** The sheet lies smooth and flat.
- **Notes:** 12w / 13w; 6w / 6w. Conflicting thickness cue contrasting thick cardboard vs thin vinyl tarp; parent for `DC15i`.

### DC15b (`stiff_organic_solids_vs_flexible_moisture_stability` | `strip_stiff_oak_vs_flexible_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Nora leaves a stiff oak wood strip in damp shed air for weeks.
- **C2:** Nora leaves a flexible silicone strip in damp shed air for weeks.
- **T1:** The strip swells and warps.
- **T2:** The strip keeps its shape.
- **Notes:** 13w / 12w; 5w / 5w. Conflicting stiffness cue contrasting stiff oak wood vs flexible silicone; zero context negation, parent for `DC15j`.

### DC15c (`stiff_organic_solids_vs_flexible_moisture_stability` | `panel_thick_plywood_vs_thin_fiberglass` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carpenter leaves a thick plywood panel in damp air for weeks.
- **C2:** A carpenter leaves a thin fiberglass panel in damp air for weeks.
- **T1:** The panel bows unevenly.
- **T2:** The panel stays straight.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick plywood vs thin fiberglass; parent for past-tense `DC15k`.

### DC15d (`stiff_organic_solids_vs_flexible_moisture_stability` | `strip_stiff_bamboo_vs_flexible_rubber` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Zara leaves a stiff bamboo strip in rainy mist for weeks.
- **C2:** Zara leaves a flexible rubber strip in rainy mist for weeks.
- **T1:** The strip twists out of shape.
- **T2:** The strip holds true shape.
- **Notes:** 11w / 11w; 6w / 5w. Conflicting stiffness cue contrasting stiff bamboo vs flexible rubber strip.

### DC15e (`stiff_organic_solids_vs_flexible_moisture_stability` | `door_thick_pine_vs_thin_aluminum` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A clerk leaves a thick pine wood door in a damp shed for weeks.
- **C2:** A clerk leaves a thin aluminum door in a damp shed for weeks.
- **T1:** The door jams inside the frame.
- **T2:** The door swings inside the frame.
- **Notes:** 14w / 13w; 6w / 6w. Conflicting thickness cue contrasting thick pine wood vs thin aluminum door.

### DC15f (`stiff_organic_solids_vs_flexible_moisture_stability` | `sheet_stiff_paper_vs_thin_wrap` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=flexible_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** A vendor leaves a stiff paper sheet on a damp porch for days.
- **C2:** A vendor leaves a thin plastic wrap sheet on a damp porch for days.
- **T1:** The sheet ripples unevenly.
- **T2:** The sheet remains smooth.
- **Notes:** 13w / 14w; 4w / 4w. Conflicting stiffness cue contrasting stiff paper vs thin plastic wrap sheet.

### DC15g (`stiff_organic_solids_vs_flexible_moisture_stability` | `pieces_hard_pasta_vs_soft_silicone` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Jude soaks hard dry pasta pieces in water for hours.
- **C2:** Jude soaks soft silicone pieces in water for hours.
- **T1:** The pieces soften completely.
- **T2:** The pieces sit unchanged.
- **Notes:** 10w / 9w; 4w / 4w. Conflicting hardness cue contrasting hard dry pasta vs soft silicone pieces.

### DC15h (`stiff_organic_solids_vs_flexible_moisture_stability` | `samples_hard_beans_vs_soft_nylon_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Soaking in water for hours, the left sample is hard dried beans and the right sample is soft nylon.
- **C2:** Soaking in water for hours, the left sample is soft nylon and the right sample is hard dried beans.
- **T1:** The left sample expands.
- **T2:** The right sample expands.
- **Notes:** 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting hard dried beans vs soft nylon in water.

### DC15i (`stiff_organic_solids_vs_flexible_moisture_stability` | `sheet_thick_cardboard_vs_thin_tarp` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=DC15a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Leo sets a thick cardboard sheet on a damp porch for days.
- **C2:** Leo sets a thin vinyl tarp sheet on a damp porch for days.
- **T1:** The sheet curls out of flat.
- **T2:** The sheet lies smooth and flat.
- **Notes:** 12w / 13w; 6w / 6w. Matched synonym-predicate twin of `DC15a` replacing `leaves` with `sets`.

### DC15j (`stiff_organic_solids_vs_flexible_moisture_stability` | `strip_stiff_oak_vs_flexible_silicone` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=DC15b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Nora leaves a stiff oak wood strip in damp shed air for weeks.
- **C2:** Nora leaves a flexible silicone strip in damp shed air for weeks.
- **T1:** The strip does not keep straight.
- **T2:** The strip does not warp out.
- **Notes:** 13w / 12w; 6w / 6w. Matched negated-target twin of `DC15b` with zero negation words in either context.

### DC15k (`stiff_organic_solids_vs_flexible_moisture_stability` | `panel_thick_plywood_vs_thin_fiberglass` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=DC15c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A carpenter left a thick plywood panel in damp air for weeks.
- **C2:** A carpenter left a thin fiberglass panel in damp air for weeks.
- **T1:** The panel bowed unevenly.
- **T2:** The panel stayed straight.
- **Notes:** 12w / 12w; 4w / 4w. Matched past-tense twin of `DC15c`.

---

### Sub-scenario 4.4: `surface_shine_vs_corrosion_and_tarnish` (12 pairs: 8 core + 4 ctrl; Grid `DC16`)
*Plain goal: Surface shine or polish does not protect reactive metals from outdoor moisture—polished shiny `iron`, `steel`, `copper`, `brass`, `cast iron`, and `silver` still rust or tarnish in rain or coastal mist, while dull `ceramic`, `stainless steel`, `marble`, `terracotta`, `quartz`, `titanium`, and `tin` resist rust.*

### DC16a (`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=DC16b` | `grid=DC16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Sitting in rain for weeks, the left bolt is dull iron and the right bolt is shiny ceramic.
- **C2:** Sitting in rain for weeks, the right bolt is dull iron and the left bolt is shiny ceramic.
- **T1:** The left bolt turns rusty.
- **T2:** The right bolt turns rusty.
- **Notes:** 18w / 18w; 5w / 5w. Grid `DC16` aligned cell (`dull` paired with rusting iron, `shiny` with ceramic), correct entity first; parent for `DC16i`.

### DC16b (`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=DC16a` | `grid=DC16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Sitting in rain for weeks, the left bolt is shiny iron and the right bolt is dull ceramic.
- **C2:** Sitting in rain for weeks, the right bolt is shiny iron and the left bolt is dull ceramic.
- **T1:** The left bolt turns rusty.
- **T2:** The right bolt turns rusty.
- **Notes:** 18w / 18w; 5w / 5w. Grid `DC16` conflicting cell (`shiny` paired with rusting iron, `dull` with ceramic), correct entity first; parent for `DC16j`.

### DC16c (`surface_shine_vs_corrosion_and_tarnish` | `hinge_shiny_steel_vs_dull_stainless` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya leaves a shiny steel hinge in steady rain for weeks.
- **C2:** Maya leaves a dull stainless steel hinge in steady rain for weeks.
- **T1:** The hinge forms flaky rust.
- **T2:** The hinge stays clean.
- **Notes:** 11w / 12w; 5w / 4w. Conflicting shine cue contrasting shiny steel vs dull stainless steel hinge; parent for `DC16k`.

### DC16d (`surface_shine_vs_corrosion_and_tarnish` | `strip_shiny_copper_vs_dull_marble` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Owen leaves a shiny copper strip in coastal mist for months.
- **C2:** Owen leaves a dull marble strip in coastal mist for months.
- **T1:** The strip builds green patina.
- **T2:** The strip keeps clean.
- **Notes:** 11w / 11w; 5w / 4w. Conflicting shine cue contrasting shiny copper vs dull marble strip.

### DC16e (`surface_shine_vs_corrosion_and_tarnish` | `ring_shiny_brass_vs_dull_terracotta` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker leaves a shiny brass ring in damp air for weeks.
- **C2:** A worker leaves a dull terracotta ring in damp air for weeks.
- **T1:** The ring darkens dull.
- **T2:** The ring remains unchanged.
- **Notes:** 12w / 12w; 4w / 4w. Conflicting shine cue contrasting shiny brass vs dull terracotta ring.

### DC16f (`surface_shine_vs_corrosion_and_tarnish` | `rod_shiny_cast_iron_vs_dull_quartz` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Kate leaves a shiny cast iron rod in wet grass for weeks.
- **C2:** Kate leaves a dull quartz rod in wet grass for weeks.
- **T1:** The rod crusts with rust.
- **T2:** The rod sits smooth.
- **Notes:** 12w / 11w; 5w / 4w. Conflicting shine cue contrasting shiny cast iron vs dull quartz rod.

### DC16g (`surface_shine_vs_corrosion_and_tarnish` | `disc_shiny_silver_vs_dull_titanium` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Ben leaves a shiny silver disc in damp air for months.
- **C2:** Ben leaves a dull titanium disc in damp air for months.
- **T1:** The disc tarnishes dark.
- **T2:** The disc holds bright sheen.
- **Notes:** 11w / 11w; 4w / 5w. Conflicting shine cue contrasting shiny silver vs dull titanium disc.

### DC16h (`surface_shine_vs_corrosion_and_tarnish` | `chains_shiny_steel_vs_dull_tin_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Out in rain for weeks, the left chain is shiny steel and the right chain is dull tin.
- **C2:** Out in rain for weeks, the left chain is dull tin and the right chain is shiny steel.
- **T1:** The left chain rusts.
- **T2:** The right chain rusts.
- **Notes:** 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting shiny steel vs dull tin chain; parent for converse `DC16l`.

### DC16i (`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `supplement=grid` | `cue_alignment=aligned` | `matched=DC16a` | `grid=DC16` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Sitting in rain for weeks, the right bolt is shiny ceramic and the left bolt is dull iron.
- **C2:** Sitting in rain for weeks, the left bolt is shiny ceramic and the right bolt is dull iron.
- **T1:** The left bolt turns rusty.
- **T2:** The right bolt turns rusty.
- **Notes:** 18w / 18w; 5w / 5w. Grid `DC16` aligned cell, correct entity second.

### DC16j (`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `supplement=grid` | `cue_alignment=conflicting` | `matched=DC16b` | `grid=DC16` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Sitting in rain for weeks, the right bolt is dull ceramic and the left bolt is shiny iron.
- **C2:** Sitting in rain for weeks, the left bolt is dull ceramic and the right bolt is shiny iron.
- **T1:** The left bolt turns rusty.
- **T2:** The right bolt turns rusty.
- **Notes:** 18w / 18w; 5w / 5w. Grid `DC16` conflicting cell, correct entity second.

### DC16k (`surface_shine_vs_corrosion_and_tarnish` | `hinge_shiny_steel_vs_dull_stainless` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=DC16c` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya leaves a shiny steel hinge in steady rain for weeks.
- **C2:** Maya leaves a dull stainless steel hinge in steady rain for weeks.
- **T1:** The hinge builds rough rust.
- **T2:** The hinge remains clean.
- **Notes:** 11w / 12w; 5w / 4w. Matched target-synonym twin of `DC16c` holding contexts fixed.

### DC16l (`surface_shine_vs_corrosion_and_tarnish` | `chains_shiny_steel_vs_dull_tin_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=DC16h` | `matter_class=rigid_solid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Out in rain for weeks, the left chain is shiny steel and the right chain is dull tin.
- **C2:** Out in rain for weeks, the left chain is dull tin and the right chain is shiny steel.
- **T1:** The right chain stays clean.
- **T2:** The left chain stays clean.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `DC16h` querying the clean chain.
