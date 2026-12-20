# Mixing, dissolving, and settling family draft — v0.1 (150 pairs: 96 core + 54 matched controls; 2 grids)

Design draft for `mixing_dissolving_and_settling`, Family 2 of 5 planned families in `material_dynamics_pilot` (`flow_pouring_and_clogging`, `mixing_dissolving_and_settling`, `thermal_conduction_and_heat_response`, `drying_curing_and_environmental_aging`, `combustion_charring_and_fire_resistance`).

- **Weighting:** `domain (material_dynamics) -> family (mixing_dissolving_and_settling) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step qualitative **water solubility vs. insoluble solids and solvent matching, dissolution rate factors (stirring, water temperature, grain size), liquid miscibility and suspension settling over time, and mixing/settling cue dissociations** across everyday materials from [substances.py](../substances.py).
- **Explicit boundary exclusions:**
  - **No top-vs-bottom density ordering of layers** → covered in `physical_dynamics_pilot/buoyancy_and_density` (`BD03`). Never query which layer sits above or below another; test only whether substances **merge into one uniform phase vs. separate**, **dissolve vs. stay solid**, or **settle out over time vs. remain mixed**.
  - **No dry mechanical sieve/mesh sizing** → covered in `material_properties_pilot/permeability_filtration_and_containment` (`PF05–PF08`).
  - **No solubility-adjective leakage in forward contexts** — never label a material `"soluble"` or `"insoluble"` in forward contexts when dissolution is what is being tested.
- **Scene minimalism & length caps:** Default to **1 material/object + 1 liquid/vessel** (at most 1 actor, no extra props); add a 2nd entity **only** when structurally required (`role_swap__variable_swap` binding controls or `mention_order` 2×2 grids). Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; zero decorative adjectives; never use `"identical"` or cardinal directions; tag every pair with `matter_class=...`, `material_evidence=...`, and `setting=...`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `solubility_in_water` | `soluble_solids_vanishing_in_water`, `dissolving_solids_and_solvent_matching`, `insoluble_grains_remaining_in_liquids`, `reverse_solubility_diagnosis` | Drafted | `MS01a–MS04i` | 37 (24 core + 13 ctrl) |
| `dissolution_rate_factors` | `stirring_vs_standing_still`, `hot_vs_cold_water_dissolving`, `fine_powder_vs_large_chunks`, `reverse_dissolution_rate_diagnosis` | Drafted | `MS05a–MS08i` | 37 (24 core + 13 ctrl) |
| `liquid_miscibility_and_suspension_settling` | `miscible_liquids_blending_uniformly`, `shaken_oil_and_water_reseparating`, `suspensions_settling_vs_true_solutions`, `reverse_miscibility_and_settling_diagnosis` | Drafted | `MS09a–MS12i` | 37 (24 core + 13 ctrl) |
| `mixing_and_settling_dissociation` | `dissolved_chunks_vs_insoluble_powder_filtering`, `sinking_yet_soluble_vs_floating_yet_insoluble`, `clear_oils_and_shaking_vs_true_miscibility`, `hot_stirred_water_vs_insoluble_solids` | Drafted | `MS13a–MS16j` | 39 (24 core + 15 ctrl; 2 grids) |
| **Total** | **16 sub-scenarios drafted** | **Drafted** | **`MS01a–MS16j`** | **150 (96 core + 54 ctrl; 2 grids)** |

## Base linguistic and wording controls (52 base + 2 grid-supplement = 54 matched pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`mention_order` (8 base + 2 grid supplement):** `MS01f↔MS01g`, `MS04f↔MS04g`, `MS05f↔MS05g`, `MS08f↔MS08g`, `MS09f↔MS09g`, `MS12f↔MS12g`, `MS13a↔MS13g`, `MS13b↔MS13h`, `MS16a↔MS16g` *(supplement)*, `MS16b↔MS16h` *(supplement)*
- **`context_voice=passive` (4):** `MS01a↔MS01h`, `MS05a↔MS05h`, `MS09a↔MS09h`, `MS13c↔MS13i`
- **`synonym_predicate` (8):** `MS02a↔MS02g`, `MS03a↔MS03g`, `MS06a↔MS06g`, `MS07a↔MS07g`, `MS10a↔MS10g`, `MS11a↔MS11g`, `MS13d↔MS13j`, `MS15a↔MS15g`
- **`target_synonym` (8):** `MS01b↔MS01i`, `MS04a↔MS04h`, `MS05b↔MS05i`, `MS08a↔MS08h`, `MS09b↔MS09i`, `MS12a↔MS12h`, `MS14a↔MS14g`, `MS16c↔MS16i`
- **`target_form=negated` (8, zero context negation):** `MS02b↔MS02h`, `MS03b↔MS03h`, `MS06b↔MS06h`, `MS07b↔MS07h`, `MS10b↔MS10h`, `MS11b↔MS11h`, `MS14b↔MS14h`, `MS15b↔MS15h`
- **`target_polarity=converse` (8):** `MS02f↔MS02i`, `MS03f↔MS03j`, `MS06f↔MS06i`, `MS07f↔MS07j`, `MS10f↔MS10i`, `MS11f↔MS11j`, `MS14f↔MS14i`, `MS16f↔MS16j`
- **`tense=past` (8):** `MS03c↔MS03i`, `MS04b↔MS04i`, `MS07c↔MS07i`, `MS08b↔MS08i`, `MS11c↔MS11i`, `MS12b↔MS12i`, `MS14c↔MS14j`, `MS15c↔MS15i`
- **Strict 2×2 dissociation grids (2):** `MS13` (`MS13a/b/g/h`, `cue_alignment × mention_order`), `MS16` (`MS16a/b/g/h`, `cue_alignment × mention_order`)

---

## Skill 1: `solubility_in_water` (`MS01a–MS04i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests whether everyday solids dissolve into uniform clear solutions in water and aqueous drinks (`table salt`, `granulated sugar`, `powdered sugar`, `baking soda`, `hard candy`, `brown sugar`, `sugar cube`, `rock salt`, `instant coffee`, `drink mix`, `bath salts`, `cotton candy`) vs. insoluble grains and solids (`dry sand`, `chalk dust`, `sawdust`, `gravel`, `coffee grounds`, `plastic beads`, `ceramic`, `cotton ball`, `granite`, `ground cinnamon`, `wood chips`, `dried lentils`, `dry rice`) or insoluble oil solvents (`cooking oil`, `motor oil`), plus reverse diagnosis from observed dissolving or grit.*

### Sub-scenario 1.1: `soluble_solids_vanishing_in_water` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Stirred into `water`, soluble grains and powders (`table salt`, `drink mix`, `instant coffee`, `baking soda`, `brown sugar`, `bath salts`) vanish into uniform solution, whereas insoluble grains (`dry sand`, `chalk dust`, `sawdust`, `gravel`, `coffee grounds`, `plastic beads`) remain solid and visible.*

### MS01a (`soluble_solids_vanishing_in_water` | `bowl_table_salt_vs_dry_sand` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Maya stirs table salt into a bowl of water.
- **C2:** Maya stirs dry sand into a bowl of water.
- **T1:** The crystals vanish into clear water.
- **T2:** The grains remain visible below.
- **Notes:** 9w / 9w; 6w / 5w. Household bowl contrast between table salt vs dry sand in water; parent for passive `MS01h`.

### MS01b (`soluble_solids_vanishing_in_water` | `bottle_drink_mix_vs_chalk_dust` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After soccer, Leo shakes drink mix into a bottle of water.
- **C2:** After soccer, Leo shakes chalk dust into a bottle of water.
- **T1:** The powder dissolves uniformly.
- **T2:** The specks linger undissolved.
- **Notes:** 11w / 11w; 4w / 4w. Sports bottle contrast between drink mix vs chalk dust; parent for `MS01i`.

### MS01c (`soluble_solids_vanishing_in_water` | `mug_instant_coffee_vs_sawdust` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Priya swirls instant coffee into a mug of water.
- **C2:** At camp, Priya swirls sawdust into a mug of water.
- **T1:** The granules disappear completely.
- **T2:** The flakes stay solid inside.
- **Notes:** 11w / 10w; 4w / 5w. Camp mug contrast between instant coffee vs sawdust.

### MS01d (`soluble_solids_vanishing_in_water` | `pail_baking_soda_vs_gravel` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In a pail of water, a cleaner stirs baking soda.
- **C2:** In a pail of water, a cleaner stirs gravel.
- **T1:** The scoop clears into solution.
- **T2:** The pieces rattle at bottom.
- **Notes:** 10w / 9w; 5w / 5w. Utility pail contrast between baking soda vs gravel.

### MS01e (`soluble_solids_vanishing_in_water` | `jug_brown_sugar_vs_coffee_grounds` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a market stall, Omar whisks brown sugar into a jug of water.
- **C2:** At a market stall, Omar whisks coffee grounds into a jug of water.
- **T1:** The batch blends away evenly.
- **T2:** The grit settles out visibly.
- **Notes:** 13w / 13w; 5w / 5w. Market-stall jug contrast between brown sugar vs coffee grounds.

### MS01f (`soluble_solids_vanishing_in_water` | `tubs_bath_salts_vs_beads_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred equally in water, the left tub holds bath salts and the right tub holds plastic beads.
- **C2:** Stirred equally in water, the right tub holds bath salts and the left tub holds plastic beads.
- **T1:** The left tub turns smooth.
- **T2:** The right tub turns smooth.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting bath salts vs plastic beads; parent for `MS01g`.

### MS01g (`soluble_solids_vanishing_in_water` | `tubs_bath_salts_vs_beads_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=MS01f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred equally in water, the right tub holds plastic beads and the left tub holds bath salts.
- **C2:** Stirred equally in water, the left tub holds plastic beads and the right tub holds bath salts.
- **T1:** The left tub turns smooth.
- **T2:** The right tub turns smooth.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `MS01f`, preserving every word while naming plastic beads first.

### MS01h (`soluble_solids_vanishing_in_water` | `bowl_table_salt_vs_dry_sand` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=MS01a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Table salt is stirred into a bowl of water by Maya.
- **C2:** Dry sand is stirred into a bowl of water by Maya.
- **T1:** The crystals vanish into clear water.
- **T2:** The grains remain visible below.
- **Notes:** 11w / 11w; 6w / 5w. Matched passive-voice twin of `MS01a` holding targets fixed.

### MS01i (`soluble_solids_vanishing_in_water` | `bottle_drink_mix_vs_chalk_dust` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=MS01b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After soccer, Leo shakes drink mix into a bottle of water.
- **C2:** After soccer, Leo shakes chalk dust into a bottle of water.
- **T1:** The powder blends completely away.
- **T2:** The specks drift around undissolved.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym twin of `MS01b` holding contexts fixed.

---

### Sub-scenario 1.2: `dissolving_solids_and_solvent_matching` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Solid lumps of soluble matter (`hard candy`, `cotton candy`, `rock salt`, `sugar cube`) shrink and break down in `water`, whereas insoluble solids (`ceramic`, `cotton ball`, `granite`) stay intact—and water dissolves `granulated sugar`, `table salt`, and `sugar cube` while `cooking oil` and `motor oil` leave them solid.*

### MS02a (`dissolving_solids_and_solvent_matching` | `cup_hard_candy_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora swirls a piece of hard candy in a cup of water.
- **C2:** Nora swirls a piece of ceramic in a cup of water.
- **T1:** The piece shrinks steadily away.
- **T2:** The piece keeps full size.
- **Notes:** 12w / 11w; 5w / 5w. Household cup contrast between hard candy vs ceramic in water; parent for `MS02g`.

### MS02b (`dissolving_solids_and_solvent_matching` | `puddle_cotton_candy_vs_cotton_ball` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a fair, Finn drops cotton candy into a puddle of water.
- **C2:** At a fair, Finn drops a cotton ball into a puddle of water.
- **T1:** The puff vanishes at once.
- **T2:** The wad holds together intact.
- **Notes:** 12w / 13w; 5w / 5w. Fairground puddle contrast between cotton candy vs cotton ball; zero context negation, parent for `MS02h`.

### MS02c (`dissolving_solids_and_solvent_matching` | `patio_rock_salt_vs_granite` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Rain splashes over a chunk of rock salt on a patio.
- **C2:** Rain splashes over a chunk of granite on a patio.
- **T1:** The chunk wears down into runoff.
- **T2:** The chunk sits unchanged outside.
- **Notes:** 11w / 10w; 6w / 5w. Patio rain contrast between rock salt vs granite.

### MS02d (`dissolving_solids_and_solvent_matching` | `sugar_water_vs_cooking_oil` | `solvent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At a camp table, Clara stirs granulated sugar into a bowl of water.
- **C2:** At a camp table, Clara stirs granulated sugar into a bowl of cooking oil.
- **T1:** The sugar dissolves completely.
- **T2:** The sugar stays gritty below.
- **Notes:** 13w / 14w; 4w / 5w. Solvent contrast for granulated sugar in water vs cooking oil.

### MS02e (`dissolving_solids_and_solvent_matching` | `salt_water_vs_motor_oil` | `solvent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic stirs table salt into a jar of water.
- **C2:** A mechanic stirs table salt into a jar of motor oil.
- **T1:** The grains disappear into solution.
- **T2:** The grains remain solid at bottom.
- **Notes:** 10w / 11w; 5w / 6w. Solvent contrast for table salt in water vs motor oil.

### MS02f (`dissolving_solids_and_solvent_matching` | `sugar_cube_water_vs_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stirred with a sugar cube, the left cup holds water and the right cup holds cooking oil.
- **C2:** Stirred with a sugar cube, the right cup holds water and the left cup holds cooking oil.
- **T1:** The left cube breaks down.
- **T2:** The right cube breaks down.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting sugar cube in water vs cooking oil; parent for converse `MS02i`.

### MS02g (`dissolving_solids_and_solvent_matching` | `cup_hard_candy_vs_ceramic` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=MS02a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Nora stirs a piece of hard candy in a cup of water.
- **C2:** Nora stirs a piece of ceramic in a cup of water.
- **T1:** The piece shrinks steadily away.
- **T2:** The piece keeps full size.
- **Notes:** 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `MS02a` replacing `swirls` with `stirs`.

### MS02h (`dissolving_solids_and_solvent_matching` | `puddle_cotton_candy_vs_cotton_ball` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=MS02b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a fair, Finn drops cotton candy into a puddle of water.
- **C2:** At a fair, Finn drops a cotton ball into a puddle of water.
- **T1:** The piece does not stay solid.
- **T2:** The piece does not dissolve away.
- **Notes:** 12w / 13w; 6w / 6w. Matched negated-target twin of `MS02b` with zero negation words in either context.

### MS02i (`dissolving_solids_and_solvent_matching` | `sugar_cube_water_vs_oil_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=MS02f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stirred with a sugar cube, the left cup holds water and the right cup holds cooking oil.
- **C2:** Stirred with a sugar cube, the right cup holds water and the left cup holds cooking oil.
- **T1:** The right cube lingers whole.
- **T2:** The left cube lingers whole.
- **Notes:** 17w / 17w; 5w / 5w. Matched converse-polarity twin of `MS02f` querying the undissolved cube.

---

### Sub-scenario 1.3: `insoluble_grains_remaining_in_liquids` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Mixing soluble powders (`powdered sugar`, `table salt`, `brown sugar`, `instant coffee`) into everyday aqueous liquids (`iced tea`, `clear broth`, `apple juice`, `vinegar`, `water`) leaves a uniform drink, whereas mixing insoluble grains and spices (`coffee grounds`, `ground cinnamon`, `wood chips`, `dried lentils`, `dry rice`, `dry sand`) leaves solid specks or grit behind.*

### MS03a (`insoluble_grains_remaining_in_liquids` | `iced_tea_sugar_vs_coffee_grounds` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Toby stirs powdered sugar into a mug of iced tea.
- **C2:** Toby stirs coffee grounds into a mug of iced tea.
- **T1:** The drink clears smoothly.
- **T2:** The grit lingers inside.
- **Notes:** 10w / 10w; 4w / 4w. Household iced-tea contrast between powdered sugar vs coffee grounds; parent for `MS03g`.

### MS03b (`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_cinnamon` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A cook stirs table salt into a pot of clear broth.
- **C2:** A cook stirs ground cinnamon into a pot of clear broth.
- **T1:** The broth turns uniform.
- **T2:** The specks drift visibly.
- **Notes:** 11w / 11w; 4w / 4w. Kitchen-prep broth contrast between table salt vs ground cinnamon; zero context negation, parent for `MS03h`.

### MS03c (`insoluble_grains_remaining_in_liquids` | `juice_brown_sugar_vs_wood_chips` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a camp stove, Ava stirs brown sugar into apple juice.
- **C2:** By a camp stove, Ava stirs wood chips into apple juice.
- **T1:** The scoop vanishes completely.
- **T2:** The chips remain whole.
- **Notes:** 11w / 11w; 4w / 4w. Camp-stove apple-juice contrast between brown sugar vs wood chips; parent for past-tense `MS03i`.

### MS03d (`insoluble_grains_remaining_in_liquids` | `vinegar_salt_vs_lentils` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a food cart, Sam stirs table salt into vinegar.
- **C2:** At a food cart, Sam stirs dried lentils into vinegar.
- **T1:** The scoop dissolves away.
- **T2:** The pieces stay solid.
- **Notes:** 10w / 10w; 4w / 4w. Food-cart vinegar contrast between table salt vs dried lentils.

### MS03e (`insoluble_grains_remaining_in_liquids` | `water_instant_coffee_vs_dry_rice` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a picnic bench, Dana shakes instant coffee into water.
- **C2:** At a picnic bench, Dana shakes dry rice into water.
- **T1:** The granules blend throughout.
- **T2:** The kernels sink unchanged.
- **Notes:** 10w / 10w; 4w / 4w. Picnic-bench water contrast between instant coffee vs dry rice.

### MS03f (`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_dry_sand_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Swirled equally in clear broth, the left bowl holds table salt and the right bowl holds dry sand.
- **C2:** Swirled equally in clear broth, the right bowl holds table salt and the left bowl holds dry sand.
- **T1:** The left bowl loses all grit.
- **T2:** The right bowl loses all grit.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting table salt vs dry sand in clear broth; parent for converse `MS03j`.

### MS03g (`insoluble_grains_remaining_in_liquids` | `iced_tea_sugar_vs_coffee_grounds` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=MS03a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Toby mixes powdered sugar into a mug of iced tea.
- **C2:** Toby mixes coffee grounds into a mug of iced tea.
- **T1:** The drink clears smoothly.
- **T2:** The grit lingers inside.
- **Notes:** 10w / 10w; 4w / 4w. Matched synonym-predicate twin of `MS03a` replacing `stirs` with `mixes`.

### MS03h (`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_cinnamon` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=MS03b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A cook stirs table salt into a pot of clear broth.
- **C2:** A cook stirs ground cinnamon into a pot of clear broth.
- **T1:** The specks do not drift around.
- **T2:** The specks do not dissolve away.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `MS03b` with zero negation words in either context.

### MS03i (`insoluble_grains_remaining_in_liquids` | `juice_brown_sugar_vs_wood_chips` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=MS03c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a camp stove, Ava stirred brown sugar into apple juice.
- **C2:** By a camp stove, Ava stirred wood chips into apple juice.
- **T1:** The scoop vanished completely.
- **T2:** The chips remained whole.
- **Notes:** 11w / 11w; 4w / 4w. Matched past-tense twin of `MS03c`.

### MS03j (`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_dry_sand_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=MS03f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Swirled equally in clear broth, the left bowl holds table salt and the right bowl holds dry sand.
- **C2:** Swirled equally in clear broth, the right bowl holds table salt and the left bowl holds dry sand.
- **T1:** The right bowl keeps solid grit.
- **T2:** The left bowl keeps solid grit.
- **Notes:** 18w / 18w; 6w / 6w. Matched converse-polarity twin of `MS03f` querying the gritty bowl.

---

### Sub-scenario 1.4: `reverse_solubility_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether stirred grains or chunks vanish completely into water vs. stay gritty or intact diagnoses either solubility (`soluble` vs. `insoluble`), the hidden solid (`instant coffee` vs `coffee grounds`, `rock salt` vs `gravel`, `bath salts` vs `plastic beads`, `brown sugar`), or the solvent (`water` vs `cooking oil`).*

### MS04a (`reverse_solubility_diagnosis` | `water_instant_coffee_vs_grounds_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred in water, the brown grains disappear completely.
- **C2:** Stirred in water, the brown grains stay gritty inside.
- **T1:** The scoop held instant coffee.
- **T2:** The scoop held coffee grounds.
- **Notes:** 8w / 9w; 5w / 5w. Reverse substance diagnosis contrasting instant coffee vs coffee grounds; parent for `MS04h`.

### MS04b (`reverse_solubility_diagnosis` | `rain_rock_salt_vs_gravel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Washed by rain, the rough chunks slowly shrink away.
- **C2:** Washed by rain, the rough chunks keep full size.
- **T1:** The pile consists of rock salt.
- **T2:** The pile consists of gravel.
- **Notes:** 9w / 9w; 6w / 5w. Reverse substance diagnosis contrasting rock salt vs gravel; parent for past-tense `MS04i`.

### MS04c (`reverse_solubility_diagnosis` | `bowl_bath_salts_vs_beads_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Swirled in warm water, the colored pieces vanish completely.
- **C2:** Swirled in warm water, the colored pieces stay solid inside.
- **T1:** The bowl received bath salts.
- **T2:** The bowl received plastic beads.
- **Notes:** 9w / 10w; 5w / 5w. Reverse substance diagnosis contrasting bath salts vs plastic beads.

### MS04d (`reverse_solubility_diagnosis` | `block_soluble_vs_insoluble_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Swirled inside water, the small block shrinks until smooth.
- **C2:** Swirled inside water, the small block keeps every crisp edge.
- **T1:** The solid is soluble.
- **T2:** The solid is insoluble.
- **Notes:** 9w / 10w; 4w / 4w. Reverse solubility-property diagnosis from shrinking vs intact edges.

### MS04e (`reverse_solubility_diagnosis` | `salt_solvent_water_vs_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stirred with table salt, the clear liquid turns smooth.
- **C2:** Stirred with table salt, the clear liquid keeps gritty crystals.
- **T1:** The bottle stores water.
- **T2:** The bottle stores cooking oil.
- **Notes:** 9w / 10w; 4w / 5w. Reverse solvent diagnosis from dissolving vs gritty table salt.

### MS04f (`reverse_solubility_diagnosis` | `scoops_brown_sugar_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred equally in water, the left scoop vanishes and the right scoop stays gritty.
- **C2:** Stirred equally in water, the right scoop vanishes and the left scoop stays gritty.
- **T1:** The left scoop carried brown sugar.
- **T2:** The right scoop carried brown sugar.
- **Notes:** 14w / 14w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which scoop held brown sugar; parent for `MS04g`.

### MS04g (`reverse_solubility_diagnosis` | `scoops_brown_sugar_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=MS04f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred equally in water, the right scoop stays gritty and the left scoop vanishes.
- **C2:** Stirred equally in water, the left scoop stays gritty and the right scoop vanishes.
- **T1:** The left scoop carried brown sugar.
- **T2:** The right scoop carried brown sugar.
- **Notes:** 14w / 14w; 6w / 6w. Strict mention-order twin of `MS04f`, preserving every word while naming the gritty scoop first.

### MS04h (`reverse_solubility_diagnosis` | `water_instant_coffee_vs_grounds_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=MS04a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred in water, the brown grains disappear completely.
- **C2:** Stirred in water, the brown grains stay gritty inside.
- **T1:** The scoop contained instant coffee.
- **T2:** The scoop contained coffee grounds.
- **Notes:** 8w / 9w; 5w / 5w. Matched target-synonym twin of `MS04a` holding contexts fixed.

### MS04i (`reverse_solubility_diagnosis` | `rain_rock_salt_vs_gravel_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=MS04b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Washed by rain, the rough chunks slowly shrank away.
- **C2:** Washed by rain, the rough chunks kept full size.
- **T1:** The pile consisted of rock salt.
- **T2:** The pile consisted of gravel.
- **Notes:** 9w / 9w; 6w / 5w. Matched past-tense twin of `MS04b`.

---

## Skill 2: `dissolution_rate_factors` (`MS05a–MS08i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests how agitation, water temperature, and particle fineness govern dissolution speed—stirring or shaking speeds dissolving vs. resting still, warm or hot water dissolves soluble solids faster than cold water, and fine powders (`powdered sugar`, `table salt`, `granulated sugar`, crushed `hard candy`) dissolve much faster than large solid lumps (`sugar cube`, `rock salt`, whole `hard candy`), plus reverse diagnosis from observed dissolving speed.*

### Sub-scenario 2.1: `stirring_vs_standing_still` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Stirring, shaking, swirling, or whisking water dissolves soluble solids (`granulated sugar`, `drink mix`, `instant coffee`, `baking soda`, `brown sugar`, `bath salts`) rapidly, whereas leaving the same container untouched leaves them piled or settled at the bottom.*

### MS05a (`stirring_vs_standing_still` | `mug_sugar_stir_vs_aside` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Elena stirs a mug of water holding granulated sugar.
- **C2:** Elena sets a mug of water holding granulated sugar aside.
- **T1:** The sugar dissolves quickly.
- **T2:** The sugar sits at bottom.
- **Notes:** 9w / 10w; 4w / 5w. Household mug contrast between stirring vs setting aside; parent for passive `MS05h`.

### MS05b (`stirring_vs_standing_still` | `bottle_drink_mix_shake_vs_rest` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By the bench, Liam shakes a bottle of water with drink mix.
- **C2:** By the bench, Liam rests a bottle of water with drink mix.
- **T1:** The powder blends away fast.
- **T2:** The powder settles at bottom.
- **Notes:** 12w / 12w; 5w / 5w. Sports bottle contrast between shaking vs resting still; parent for `MS05i`.

### MS05c (`stirring_vs_standing_still` | `cup_instant_coffee_swirl_vs_untouched` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Nadia swirls a cup of water with instant coffee.
- **C2:** At camp, Nadia leaves a cup of water with instant coffee untouched.
- **T1:** The granules vanish within seconds.
- **T2:** The granules linger for minutes.
- **Notes:** 11w / 12w; 5w / 5w. Camp cup contrast between swirling vs leaving untouched.

### MS05d (`stirring_vs_standing_still` | `pail_baking_soda_stir_vs_still` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In a pail of water, a cleaner stirs baking soda briskly.
- **C2:** In a pail of water, a cleaner lets baking soda sit still.
- **T1:** The powder disappears rapidly.
- **T2:** The powder stays piled below.
- **Notes:** 11w / 12w; 4w / 5w. Utility pail contrast between stirring briskly vs letting sit still.

### MS05e (`stirring_vs_standing_still` | `jug_brown_sugar_whisk_vs_untouched` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a stand, Hugo whisks brown sugar inside a jug of iced tea.
- **C2:** At a stand, Hugo leaves brown sugar untouched inside a jug of iced tea.
- **T1:** The sugar spreads evenly fast.
- **T2:** The sugar remains clumped below.
- **Notes:** 13w / 14w; 5w / 5w. Street-stand jug contrast between whisking vs leaving untouched.

### MS05f (`stirring_vs_standing_still` | `tubs_bath_salts_swirl_vs_still_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** With bath salts in water, the left tub is swirled and the right tub sits still.
- **C2:** With bath salts in water, the right tub is swirled and the left tub sits still.
- **T1:** The left salts break down first.
- **T2:** The right salts break down first.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting swirled vs still bath salts; parent for `MS05g`.

### MS05g (`stirring_vs_standing_still` | `tubs_bath_salts_swirl_vs_still_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=MS05f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** With bath salts in water, the right tub sits still and the left tub is swirled.
- **C2:** With bath salts in water, the left tub sits still and the right tub is swirled.
- **T1:** The left salts break down first.
- **T2:** The right salts break down first.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `MS05f`, preserving every word while naming the still tub first.

### MS05h (`stirring_vs_standing_still` | `mug_sugar_stir_vs_aside` | `action_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=MS05a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** A mug of water holding granulated sugar is stirred by Elena.
- **C2:** A mug of water holding granulated sugar is set aside by Elena.
- **T1:** The sugar dissolves quickly.
- **T2:** The sugar sits at bottom.
- **Notes:** 11w / 12w; 4w / 5w. Matched passive-voice twin of `MS05a` holding targets fixed.

### MS05i (`stirring_vs_standing_still` | `bottle_drink_mix_shake_vs_rest` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=MS05b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By the bench, Liam shakes a bottle of water with drink mix.
- **C2:** By the bench, Liam rests a bottle of water with drink mix.
- **T1:** The powder mixes evenly fast.
- **T2:** The powder pools at bottom.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym twin of `MS05b` holding contexts fixed.

---

### Sub-scenario 2.2: `hot_vs_cold_water_dissolving` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Warm or hot water dissolves soluble solids (`sugar cube`, `instant coffee`, `hard candy`, `brown sugar`, `rock salt`, `table salt`) noticeably faster than cold or icy water.*

### MS06a (`hot_vs_cold_water_dissolving` | `mug_sugar_cube_hot_vs_cold` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Iris drops a sugar cube into a mug of hot water.
- **C2:** Iris drops a sugar cube into a mug of cold water.
- **T1:** The cube breaks apart rapidly.
- **T2:** The cube holds shape at first.
- **Notes:** 11w / 11w; 5w / 6w. Household mug contrast between hot vs cold water on a sugar cube; parent for `MS06g`.

### MS06b (`hot_vs_cold_water_dissolving` | `cup_instant_coffee_warm_vs_icy` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Jude stirs instant coffee into warm water.
- **C2:** At camp, Jude stirs instant coffee into icy water.
- **T1:** The granules dissolve right away.
- **T2:** The granules linger for minutes.
- **Notes:** 9w / 9w; 5w / 5w. Camp cup contrast between warm vs icy water on instant coffee; zero context negation, parent for `MS06h`.

### MS06c (`hot_vs_cold_water_dissolving` | `candy_warm_vs_cold_water` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After practice, Kate swirls a hard candy in warm water.
- **C2:** After practice, Kate swirls a hard candy in cold water.
- **T1:** The candy shrinks noticeably fast.
- **T2:** The candy stays bulky for minutes.
- **Notes:** 10w / 10w; 5w / 6w. Hard-candy contrast in warm vs cold water.

### MS06d (`hot_vs_cold_water_dissolving` | `bowl_brown_sugar_hot_vs_cold` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A baker stirs brown sugar into a bowl of hot water.
- **C2:** A baker stirs brown sugar into a bowl of cold water.
- **T1:** The sugar vanishes quickly.
- **T2:** The sugar remains gritty at first.
- **Notes:** 11w / 11w; 4w / 6w. Bakery bowl contrast between hot vs cold water on brown sugar.

### MS06e (`hot_vs_cold_water_dissolving` | `bucket_rock_salt_hot_vs_cold` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In a wash bucket, a crew stirs rock salt into hot water.
- **C2:** In a wash bucket, a crew stirs rock salt into cold water.
- **T1:** The crystals disappear briskly.
- **T2:** The crystals sit intact at first.
- **Notes:** 12w / 12w; 4w / 6w. Street-crew bucket contrast between hot vs cold water on rock salt.

### MS06f (`hot_vs_cold_water_dissolving` | `cups_table_salt_hot_vs_cold_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stirred equally with table salt, the left cup holds hot water and the right cup holds cold water.
- **C2:** Stirred equally with table salt, the right cup holds hot water and the left cup holds cold water.
- **T1:** The left salt finishes first.
- **T2:** The right salt finishes first.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting hot vs cold water with table salt; parent for converse `MS06i`.

### MS06g (`hot_vs_cold_water_dissolving` | `mug_sugar_cube_hot_vs_cold` | `temperature_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=MS06a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Iris places a sugar cube into a mug of hot water.
- **C2:** Iris places a sugar cube into a mug of cold water.
- **T1:** The cube breaks apart rapidly.
- **T2:** The cube holds shape at first.
- **Notes:** 11w / 11w; 5w / 6w. Matched synonym-predicate twin of `MS06a` replacing `drops` with `places`.

### MS06h (`hot_vs_cold_water_dissolving` | `cup_instant_coffee_warm_vs_icy` | `temperature_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=MS06b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Jude stirs instant coffee into warm water.
- **C2:** At camp, Jude stirs instant coffee into icy water.
- **T1:** The granules do not linger long.
- **T2:** The granules do not dissolve fast.
- **Notes:** 9w / 9w; 6w / 6w. Matched negated-target twin of `MS06b` with zero negation words in either context.

### MS06i (`hot_vs_cold_water_dissolving` | `cups_table_salt_hot_vs_cold_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=MS06f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stirred equally with table salt, the left cup holds hot water and the right cup holds cold water.
- **C2:** Stirred equally with table salt, the right cup holds hot water and the left cup holds cold water.
- **T1:** The right salt lags behind.
- **T2:** The left salt lags behind.
- **Notes:** 18w / 18w; 5w / 5w. Matched converse-polarity twin of `MS06f` querying the slower cup.

---

### Sub-scenario 2.3: `fine_powder_vs_large_chunks` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Fine powders and grains (`powdered sugar`, `table salt`, `granulated sugar`, crushed `hard candy`) dissolve much faster in water than packed cubes or coarse chunks of the same material (`sugar cube`, `rock salt`, whole `hard candy`).*

### MS07a (`fine_powder_vs_large_chunks` | `bowl_powdered_sugar_vs_cube` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Luis stirs powdered sugar into a bowl of water.
- **C2:** Luis stirs a sugar cube into a bowl of water.
- **T1:** The sugar vanishes right away.
- **T2:** The cube shrinks slowly.
- **Notes:** 9w / 10w; 5w / 4w. Household bowl contrast between powdered sugar vs sugar cube; parent for `MS07g`.

### MS07b (`fine_powder_vs_large_chunks` | `pail_fine_salt_vs_rock_salt` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker stirs fine table salt into a pail of water.
- **C2:** A worker stirs coarse rock salt into a pail of water.
- **T1:** The fine grains dissolve quickly.
- **T2:** The coarse chunks linger below.
- **Notes:** 11w / 11w; 5w / 5w. Utility pail contrast between fine table salt vs coarse rock salt; zero context negation, parent for `MS07h`.

### MS07c (`fine_powder_vs_large_chunks` | `cup_crushed_vs_whole_candy` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a stand, Mia drops crushed hard candy into a cup of water.
- **C2:** At a stand, Mia drops whole hard candy into a cup of water.
- **T1:** The crumbs disappear rapidly.
- **T2:** The lump stays solid for minutes.
- **Notes:** 13w / 13w; 4w / 6w. Stand cup contrast between crushed vs whole hard candy; parent for past-tense `MS07i`.

### MS07d (`fine_powder_vs_large_chunks` | `mug_granulated_sugar_vs_cube` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** By a stream, Noah swirls granulated sugar inside a mug of water.
- **C2:** By a stream, Noah swirls a sugar cube inside a mug of water.
- **T1:** The loose grains blend quickly.
- **T2:** The packed block holds firm.
- **Notes:** 12w / 13w; 5w / 5w. Streamside mug contrast between granulated sugar vs sugar cube.

### MS07e (`fine_powder_vs_large_chunks` | `pavement_table_salt_vs_rock_salt` | `form_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** On wet pavement, a crew spreads fine table salt.
- **C2:** On wet pavement, a crew spreads large rock salt.
- **T1:** The powder breaks down fast.
- **T2:** The chunks remain visible at first.
- **Notes:** 9w / 9w; 5w / 6w. Wet-pavement contrast between fine table salt vs large rock salt.

### MS07f (`fine_powder_vs_large_chunks` | `jars_table_salt_vs_rock_salt_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Stirred equally in water, the left jar holds table salt and the right jar holds rock salt.
- **C2:** Stirred equally in water, the right jar holds table salt and the left jar holds rock salt.
- **T1:** The left salt finishes first.
- **T2:** The right salt finishes first.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting table salt vs rock salt; parent for converse `MS07j`.

### MS07g (`fine_powder_vs_large_chunks` | `bowl_powdered_sugar_vs_cube` | `form_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=MS07a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Luis swirls powdered sugar into a bowl of water.
- **C2:** Luis swirls a sugar cube into a bowl of water.
- **T1:** The sugar vanishes right away.
- **T2:** The cube shrinks slowly.
- **Notes:** 9w / 10w; 5w / 4w. Matched synonym-predicate twin of `MS07a` replacing `stirs` with `swirls`.

### MS07h (`fine_powder_vs_large_chunks` | `pail_fine_salt_vs_rock_salt` | `form_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=MS07b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A worker stirs fine table salt into a pail of water.
- **C2:** A worker stirs coarse rock salt into a pail of water.
- **T1:** The salt does not linger long.
- **T2:** The salt does not dissolve fast.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `MS07b` with zero negation words in either context.

### MS07i (`fine_powder_vs_large_chunks` | `cup_crushed_vs_whole_candy` | `form_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=MS07c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a stand, Mia dropped crushed hard candy into a cup of water.
- **C2:** At a stand, Mia dropped whole hard candy into a cup of water.
- **T1:** The crumbs disappeared rapidly.
- **T2:** The lump stayed solid for minutes.
- **Notes:** 13w / 13w; 4w / 6w. Matched past-tense twin of `MS07c`.

### MS07j (`fine_powder_vs_large_chunks` | `jars_table_salt_vs_rock_salt_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=MS07f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Stirred equally in water, the left jar holds table salt and the right jar holds rock salt.
- **C2:** Stirred equally in water, the right jar holds table salt and the left jar holds rock salt.
- **T1:** The right salt takes longer.
- **T2:** The left salt takes longer.
- **Notes:** 17w / 17w; 5w / 5w. Matched converse-polarity twin of `MS07f` querying the slower salt.

---

### Sub-scenario 2.4: `reverse_dissolution_rate_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a soluble solid dissolves within seconds vs. sits whole or grainy for minutes diagnoses hot vs. cold water (`sugar cube`, `instant coffee`, `brown sugar`), stirred vs. untouched water (`drink mix`), or fine powder vs. coarse chunks (`table salt` vs `rock salt`, `fine powder` vs `solid chunks`).*

### MS08a (`reverse_dissolution_rate_diagnosis` | `mug_sugar_cube_temp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dropped into a mug of water, the sugar cube dissolves within seconds.
- **C2:** Dropped into a mug of water, the sugar cube sits mostly whole for minutes.
- **T1:** The mug holds hot water.
- **T2:** The mug holds cold water.
- **Notes:** 12w / 14w; 5w / 5w. Reverse water-temperature diagnosis from sugar-cube dissolving speed; parent for `MS08h`.

### MS08b (`reverse_dissolution_rate_diagnosis` | `jar_table_vs_rock_salt_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred into cool water, the salt in the jar vanishes almost at once.
- **C2:** Stirred into cool water, the salt in the jar stays chunky for minutes.
- **T1:** The jar carries table salt.
- **T2:** The jar carries rock salt.
- **Notes:** 13w / 13w; 5w / 5w. Reverse grain-size substance diagnosis from salt dissolving speed; parent for past-tense `MS08i`.

### MS08c (`reverse_dissolution_rate_diagnosis` | `bottle_drink_mix_agitation_reverse` | `outcome_swap__action_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Inside a bottle of water, the drink mix dissolves evenly within seconds.
- **C2:** Inside a bottle of water, the drink mix sits piled at bottom for minutes.
- **T1:** Someone shook the bottle.
- **T2:** Someone left the bottle still.
- **Notes:** 12w / 14w; 4w / 5w. Reverse agitation diagnosis from drink-mix dissolving vs settling.

### MS08d (`reverse_dissolution_rate_diagnosis` | `camp_cup_coffee_temp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Inside a camp cup of water, the instant coffee vanishes right away.
- **C2:** Inside a camp cup of water, the instant coffee stays grainy for minutes.
- **T1:** The cup stores warm water.
- **T2:** The cup stores cold water.
- **Notes:** 12w / 13w; 5w / 5w. Reverse water-temperature diagnosis from instant-coffee dissolving speed.

### MS08e (`reverse_dissolution_rate_diagnosis` | `scoop_powder_vs_chunks_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Stirred equally in cool water, the soluble scoop vanishes right away.
- **C2:** Stirred equally in cool water, the soluble scoop shrinks very slowly.
- **T1:** The scoop came as fine powder.
- **T2:** The scoop came as solid chunks.
- **Notes:** 11w / 11w; 6w / 6w. Reverse particle-size diagnosis from dissolving speed of an anonymous soluble solid.

### MS08f (`reverse_dissolution_rate_diagnosis` | `cups_brown_sugar_hot_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** With brown sugar in two cups, the left dissolves fast and the right stays grainy.
- **C2:** With brown sugar in two cups, the right dissolves fast and the left stays grainy.
- **T1:** The left cup keeps hot water.
- **T2:** The right cup keeps hot water.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which cup holds hot water; parent for `MS08g`.

### MS08g (`reverse_dissolution_rate_diagnosis` | `cups_brown_sugar_hot_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=MS08f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** With brown sugar in two cups, the right stays grainy and the left dissolves fast.
- **C2:** With brown sugar in two cups, the left stays grainy and the right dissolves fast.
- **T1:** The left cup keeps hot water.
- **T2:** The right cup keeps hot water.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `MS08f`, preserving every word while naming the slow cup first.

### MS08h (`reverse_dissolution_rate_diagnosis` | `mug_sugar_cube_temp_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=MS08a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Dropped into a mug of water, the sugar cube dissolves within seconds.
- **C2:** Dropped into a mug of water, the sugar cube sits mostly whole for minutes.
- **T1:** The mug contains steaming water.
- **T2:** The mug contains chilled water.
- **Notes:** 12w / 14w; 5w / 5w. Matched target-synonym twin of `MS08a` holding contexts fixed.

### MS08i (`reverse_dissolution_rate_diagnosis` | `jar_table_vs_rock_salt_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=MS08b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred into cool water, the salt in the jar vanished almost at once.
- **C2:** Stirred into cool water, the salt in the jar stayed chunky for minutes.
- **T1:** The jar carried table salt.
- **T2:** The jar carried rock salt.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `MS08b`.

---

## Skill 3: `liquid_miscibility_and_suspension_settling` (`MS09a–MS12i`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests liquid miscibility and suspension settling over time—mutually miscible liquids (`vinegar`, `rubbing alcohol`, `apple juice`, `cranberry juice`, `orange juice`, `milk`, `clear broth`, `iced tea`, `black coffee`, `water`) blend uniformly and stay mixed after shaking whereas immiscible oils (`olive oil`, `paint thinner`, `peanut oil`, `sesame oil`, `melted butter`, `baby oil`, `motor oil`, `mineral oil`, `cooking oil`) stay separated or split back apart; and undisturbed suspensions (`muddy water`, `coffee grounds`, `chalk dust`, `dry sand`, `cornmeal`) settle out sediment while true solutions (`iced tea`, `instant coffee`, `table salt`, `rock salt`, `granulated sugar`, `drink mix`, `apple juice`) stay uniform, plus reverse diagnosis.*

### Sub-scenario 3.1: `miscible_liquids_blending_uniformly` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Stirring two miscible liquids merges them into one uniform phase, whereas stirring an immiscible oil with an aqueous liquid leaves them separated.*

### MS09a (`miscible_liquids_blending_uniformly` | `bowl_vinegar_vs_olive_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Vera stirs vinegar into a bowl of water.
- **C2:** Vera stirs olive oil into a bowl of water.
- **T1:** The liquids blend into one layer.
- **T2:** The liquids split into two layers.
- **Notes:** 8w / 9w; 6w / 6w. Household bowl contrast between vinegar vs olive oil in water; parent for passive `MS09h`.

### MS09b (`miscible_liquids_blending_uniformly` | `jar_alcohol_vs_paint_thinner` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A painter stirs rubbing alcohol into a jar of water.
- **C2:** A painter stirs paint thinner into a jar of water.
- **T1:** The liquids merge evenly together.
- **T2:** The liquids pull apart inside.
- **Notes:** 10w / 10w; 5w / 5w. Workshop jar contrast between rubbing alcohol vs paint thinner; parent for `MS09i`.

### MS09c (`miscible_liquids_blending_uniformly` | `cup_apple_juice_vs_peanut_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Ravi swirls apple juice into a cup of water.
- **C2:** At camp, Ravi swirls peanut oil into a cup of water.
- **T1:** The mixture turns smooth throughout.
- **T2:** The mixture beads into droplets.
- **Notes:** 11w / 11w; 5w / 5w. Camp cup contrast between apple juice vs peanut oil.

### MS09d (`miscible_liquids_blending_uniformly` | `tea_cranberry_vs_sesame_oil` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a food cart, Sara whisks cranberry juice into iced tea.
- **C2:** At a food cart, Sara whisks sesame oil into iced tea.
- **T1:** The drink mixes completely smooth.
- **T2:** The drink streaks with slick pools.
- **Notes:** 11w / 11w; 5w / 6w. Street-cart contrast between cranberry juice vs sesame oil in iced tea.

### MS09e (`miscible_liquids_blending_uniformly` | `coffee_milk_vs_melted_butter` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a bench, Theo pours milk into a mug of black coffee.
- **C2:** By a bench, Theo pours melted butter into a mug of black coffee.
- **T1:** The liquids unite evenly inside.
- **T2:** The liquids part sharply inside.
- **Notes:** 12w / 13w; 5w / 5w. Bench mug contrast between milk vs melted butter in black coffee.

### MS09f (`miscible_liquids_blending_uniformly` | `cups_vinegar_vs_baby_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred equally with water, the left cup gets vinegar and the right cup gets baby oil.
- **C2:** Stirred equally with water, the right cup gets vinegar and the left cup gets baby oil.
- **T1:** The left cup stays uniform.
- **T2:** The right cup stays uniform.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting vinegar vs baby oil; parent for `MS09g`.

### MS09g (`miscible_liquids_blending_uniformly` | `cups_vinegar_vs_baby_oil_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=MS09f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred equally with water, the right cup gets baby oil and the left cup gets vinegar.
- **C2:** Stirred equally with water, the left cup gets baby oil and the right cup gets vinegar.
- **T1:** The left cup stays uniform.
- **T2:** The right cup stays uniform.
- **Notes:** 16w / 16w; 5w / 5w. Strict mention-order twin of `MS09f`, preserving every word while naming baby oil first.

### MS09h (`miscible_liquids_blending_uniformly` | `bowl_vinegar_vs_olive_oil` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=MS09a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Vinegar is stirred into a bowl of water by Vera.
- **C2:** Olive oil is stirred into a bowl of water by Vera.
- **T1:** The liquids blend into one layer.
- **T2:** The liquids split into two layers.
- **Notes:** 10w / 11w; 6w / 6w. Matched passive-voice twin of `MS09a` holding targets fixed.

### MS09i (`miscible_liquids_blending_uniformly` | `jar_alcohol_vs_paint_thinner` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=MS09b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A painter stirs rubbing alcohol into a jar of water.
- **C2:** A painter stirs paint thinner into a jar of water.
- **T1:** The liquids combine into one.
- **T2:** The liquids divide into two.
- **Notes:** 10w / 10w; 5w / 5w. Matched target-synonym twin of `MS09b` holding contexts fixed.

---

### Sub-scenario 3.2: `shaken_oil_and_water_reseparating` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Shaken vigorously and then set still, miscible liquid pairs stay evenly blended, whereas immiscible oil-and-aqueous pairs separate back into distinct layers.*

### MS10a (`shaken_oil_and_water_reseparating` | `jar_juice_vs_sesame_oil_rest` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen shakes apple juice with water in a jar, then lets it sit.
- **C2:** Owen shakes sesame oil with water in a jar, then lets it sit.
- **T1:** The mixture stays evenly blended.
- **T2:** The mixture breaks back apart.
- **Notes:** 13w / 13w; 5w / 5w. Household jar contrast between shaken apple juice vs sesame oil after resting; parent for `MS10g`.

### MS10b (`shaken_oil_and_water_reseparating` | `bottle_alcohol_vs_motor_oil_rest` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic shakes rubbing alcohol with water in a bottle, then waits.
- **C2:** A mechanic shakes motor oil with water in a bottle, then waits.
- **T1:** The contents hold together smoothly.
- **T2:** The contents separate into bands.
- **Notes:** 12w / 12w; 5w / 5w. Garage bottle contrast between rubbing alcohol vs motor oil; zero context negation, parent for `MS10h`.

### MS10c (`shaken_oil_and_water_reseparating` | `broth_vinegar_vs_olive_oil_rest` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In a diner bottle, Zoe shakes vinegar with clear broth, then rests it.
- **C2:** In a diner bottle, Zoe shakes olive oil with clear broth, then rests it.
- **T1:** The blend remains uniform throughout.
- **T2:** The blend divides into layers.
- **Notes:** 13w / 14w; 5w / 5w. Diner-bottle contrast between vinegar vs olive oil with clear broth.

### MS10d (`shaken_oil_and_water_reseparating` | `flask_cranberry_vs_peanut_oil_rest` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Rosa shakes cranberry juice with water in a flask, then pauses.
- **C2:** At camp, Rosa shakes peanut oil with water in a flask, then pauses.
- **T1:** The flask keeps one steady phase.
- **T2:** The flask forms two sharp bands.
- **Notes:** 13w / 13w; 6w / 6w. Camp-flask contrast between cranberry juice vs peanut oil.

### MS10e (`shaken_oil_and_water_reseparating` | `cooler_orange_vs_mineral_oil_rest` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a cooler, Kyle shakes orange juice with water, then sets it still.
- **C2:** By a cooler, Kyle shakes mineral oil with water, then sets it still.
- **T1:** The liquid continues evenly mixed.
- **T2:** The liquid splits into sections.
- **Notes:** 13w / 13w; 5w / 5w. Sideline contrast between orange juice vs mineral oil.

### MS10f (`shaken_oil_and_water_reseparating` | `bottles_vinegar_vs_cooking_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Shaken equally with water then rested, the left bottle holds vinegar and the right holds cooking oil.
- **C2:** Shaken equally with water then rested, the right bottle holds vinegar and the left holds cooking oil.
- **T1:** The right bottle parts into layers.
- **T2:** The left bottle parts into layers.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting vinegar vs cooking oil; parent for converse `MS10i`.

### MS10g (`shaken_oil_and_water_reseparating` | `jar_juice_vs_sesame_oil_rest` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=MS10a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Owen mixes apple juice with water in a jar, then lets it sit.
- **C2:** Owen mixes sesame oil with water in a jar, then lets it sit.
- **T1:** The mixture stays evenly blended.
- **T2:** The mixture breaks back apart.
- **Notes:** 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `MS10a` replacing `shakes` with `mixes`.

### MS10h (`shaken_oil_and_water_reseparating` | `bottle_alcohol_vs_motor_oil_rest` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=MS10b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A mechanic shakes rubbing alcohol with water in a bottle, then waits.
- **C2:** A mechanic shakes motor oil with water in a bottle, then waits.
- **T1:** The contents do not separate apart.
- **T2:** The contents do not stay blended.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `MS10b` with zero negation words in either context.

### MS10i (`shaken_oil_and_water_reseparating` | `bottles_vinegar_vs_cooking_oil_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=MS10f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Shaken equally with water then rested, the left bottle holds vinegar and the right holds cooking oil.
- **C2:** Shaken equally with water then rested, the right bottle holds vinegar and the left holds cooking oil.
- **T1:** The left bottle stays smoothly mixed.
- **T2:** The right bottle stays smoothly mixed.
- **Notes:** 17w / 17w; 6w / 6w. Matched converse-polarity twin of `MS10f` querying the miscible bottle.

---

### Sub-scenario 3.3: `suspensions_settling_vs_true_solutions` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Left undisturbed for hours, stirred insoluble suspensions (`muddy water`, `coffee grounds`, `chalk dust`, `dry sand`, `cornmeal`) drop visible sediment to the bottom, whereas small below-saturation solutions (`iced tea`, `instant coffee`, `table salt`, `rock salt`, `granulated sugar`, `drink mix`) stay uniform throughout.*

### MS11a (`suspensions_settling_vs_true_solutions` | `jar_muddy_water_vs_iced_tea_settle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Mila leaves a jar of stirred muddy water untouched for hours.
- **C2:** Mila leaves a jar of stirred iced tea untouched for hours.
- **T1:** The jar settles with sediment below.
- **T2:** The jar stays uniform throughout.
- **Notes:** 11w / 11w; 6w / 5w. Camp-jar settling contrast between muddy water vs iced tea; parent for `MS11g`.

### MS11b (`suspensions_settling_vs_true_solutions` | `cup_coffee_grounds_vs_instant_settle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Gavin stirs a pinch of coffee grounds in a cup of water, then lets it rest.
- **C2:** Gavin stirs a pinch of instant coffee in a cup of water, then lets it rest.
- **T1:** The cup collects grit at bottom.
- **T2:** The cup holds even color throughout.
- **Notes:** 16w / 16w; 6w / 6w. Household cup contrast between coffee grounds vs instant coffee; zero context negation, parent for `MS11h`.

### MS11c (`suspensions_settling_vs_true_solutions` | `bowl_chalk_dust_vs_table_salt_settle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After stirring a pinch of chalk dust in a bowl of water, Tessa waits overnight.
- **C2:** After stirring a pinch of table salt in a bowl of water, Tessa waits overnight.
- **T1:** The bowl drops pale powder below.
- **T2:** The bowl remains clear throughout.
- **Notes:** 15w / 15w; 6w / 5w. Overnight bowl contrast between chalk dust vs table salt; parent for past-tense `MS11i`.

### MS11d (`suspensions_settling_vs_true_solutions` | `pail_dry_sand_vs_rock_salt_settle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In a pail of water, a crew stirs a pinch of dry sand, then pauses.
- **C2:** In a pail of water, a crew stirs a pinch of rock salt, then pauses.
- **T1:** The pail gathers grit at bottom.
- **T2:** The pail keeps clear water throughout.
- **Notes:** 15w / 15w; 6w / 6w. Utility-pail contrast between dry sand vs rock salt.

### MS11e (`suspensions_settling_vs_true_solutions` | `jar_cornmeal_vs_sugar_settle` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Diego stirs a spoonful of cornmeal into a jar of water and sets it still.
- **C2:** Diego stirs a spoonful of granulated sugar into a jar of water and sets it still.
- **T1:** The mixture clears on top with grit below.
- **T2:** The mixture continues even from top to bottom.
- **Notes:** 15w / 16w; 8w / 8w. Workshop-jar contrast between cornmeal vs granulated sugar.

### MS11f (`suspensions_settling_vs_true_solutions` | `cups_cornmeal_vs_drink_mix_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Stirred lightly in water then rested, the left cup holds cornmeal and the right cup holds drink mix.
- **C2:** Stirred lightly in water then rested, the right cup holds cornmeal and the left cup holds drink mix.
- **T1:** The left cup builds sediment below.
- **T2:** The right cup builds sediment below.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting cornmeal vs drink mix; parent for converse `MS11j`.

### MS11g (`suspensions_settling_vs_true_solutions` | `jar_muddy_water_vs_iced_tea_settle` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=MS11a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Mila keeps a jar of stirred muddy water untouched for hours.
- **C2:** Mila keeps a jar of stirred iced tea untouched for hours.
- **T1:** The jar settles with sediment below.
- **T2:** The jar stays uniform throughout.
- **Notes:** 11w / 11w; 6w / 5w. Matched synonym-predicate twin of `MS11a` replacing `leaves` with `keeps`.

### MS11h (`suspensions_settling_vs_true_solutions` | `cup_coffee_grounds_vs_instant_settle` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=MS11b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Gavin stirs a pinch of coffee grounds in a cup of water, then lets it rest.
- **C2:** Gavin stirs a pinch of instant coffee in a cup of water, then lets it rest.
- **T1:** The cup does not stay uniform.
- **T2:** The cup does not collect grit.
- **Notes:** 16w / 16w; 6w / 6w. Matched negated-target twin of `MS11b` with zero negation words in either context.

### MS11i (`suspensions_settling_vs_true_solutions` | `bowl_chalk_dust_vs_table_salt_settle` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=MS11c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** After stirring a pinch of chalk dust in a bowl of water, Tessa waited overnight.
- **C2:** After stirring a pinch of table salt in a bowl of water, Tessa waited overnight.
- **T1:** The bowl dropped pale powder below.
- **T2:** The bowl remained clear throughout.
- **Notes:** 15w / 15w; 6w / 5w. Matched past-tense twin of `MS11c`.

### MS11j (`suspensions_settling_vs_true_solutions` | `cups_cornmeal_vs_drink_mix_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=MS11f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Stirred lightly in water then rested, the left cup holds cornmeal and the right cup holds drink mix.
- **C2:** Stirred lightly in water then rested, the right cup holds cornmeal and the left cup holds drink mix.
- **T1:** The right cup stays evenly mixed.
- **T2:** The left cup stays evenly mixed.
- **Notes:** 18w / 18w; 6w / 6w. Matched converse-polarity twin of `MS11f` querying the true solution.

---

### Sub-scenario 3.4: `reverse_miscibility_and_settling_diagnosis` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Observing whether a shaken liquid mixture stays blended vs. splits into layers, or whether a resting mixture drops sediment vs. stays uniform over hours, diagnoses either miscibility (`miscible` vs. `immiscible`) or the hidden substance (`vinegar` vs `mineral oil`, `muddy water` vs `apple juice`, `rubbing alcohol` vs `motor oil`, `chalk dust` vs `table salt`, `olive oil`).*

### MS12a (`reverse_miscibility_and_settling_diagnosis` | `jar_vinegar_vs_mineral_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken with water and left still, the jar stays evenly blended.
- **C2:** Shaken with water and left still, the jar splits into two layers.
- **T1:** The jar holds vinegar.
- **T2:** The jar holds mineral oil.
- **Notes:** 11w / 12w; 4w / 5w. Reverse miscibility diagnosis contrasting vinegar vs mineral oil; parent for `MS12h`.

### MS12b (`reverse_miscibility_and_settling_diagnosis` | `jar_muddy_water_vs_juice_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Standing untouched for hours, the stirred jar settles silt along the bottom.
- **C2:** Standing untouched for hours, the stirred jar stays even from top to bottom.
- **T1:** The jar carries muddy water.
- **T2:** The jar carries apple juice.
- **Notes:** 12w / 13w; 5w / 5w. Reverse settling diagnosis contrasting muddy water vs apple juice; parent for past-tense `MS12i`.

### MS12c (`reverse_miscibility_and_settling_diagnosis` | `bottle_alcohol_vs_motor_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Stirred into a bottle of water, the liquid merges into one smooth layer.
- **C2:** Stirred into a bottle of water, the liquid separates into distinct pools.
- **T1:** The bottle stores rubbing alcohol.
- **T2:** The bottle stores motor oil.
- **Notes:** 13w / 12w; 5w / 5w. Reverse miscibility diagnosis contrasting rubbing alcohol vs motor oil.

### MS12d (`reverse_miscibility_and_settling_diagnosis` | `miscible_vs_immiscible_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=liquid` | `material_evidence=anonymous_substance` | `setting=workshop_shipping`)
- **C1:** Shaken with water and rested, the pair stays blended as one.
- **C2:** Shaken with water and rested, the pair parts into two bands.
- **T1:** The liquids are miscible.
- **T2:** The liquids are immiscible.
- **Notes:** 11w / 11w; 4w / 4w. Reverse property diagnosis from staying blended vs separating.

### MS12e (`reverse_miscibility_and_settling_diagnosis` | `cup_chalk_dust_vs_salt_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Stirred lightly in a cup of water then left overnight, the cup gathers white powder below.
- **C2:** Stirred lightly in a cup of water then left overnight, the cup stays clear throughout.
- **T1:** The cup received chalk dust.
- **T2:** The cup received table salt.
- **Notes:** 16w / 15w; 5w / 5w. Reverse suspension diagnosis contrasting chalk dust vs table salt.

### MS12f (`reverse_miscibility_and_settling_diagnosis` | `bottles_olive_oil_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Shaken with water then rested, the left bottle stays blended and the right bottle separates.
- **C2:** Shaken with water then rested, the right bottle stays blended and the left bottle separates.
- **T1:** The right bottle keeps olive oil.
- **T2:** The left bottle keeps olive oil.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which bottle holds olive oil; parent for `MS12g`.

### MS12g (`reverse_miscibility_and_settling_diagnosis` | `bottles_olive_oil_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=MS12f` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Shaken with water then rested, the right bottle separates and the left bottle stays blended.
- **C2:** Shaken with water then rested, the left bottle separates and the right bottle stays blended.
- **T1:** The right bottle keeps olive oil.
- **T2:** The left bottle keeps olive oil.
- **Notes:** 15w / 15w; 6w / 6w. Strict mention-order twin of `MS12f`, preserving every word while naming the separating bottle first.

### MS12h (`reverse_miscibility_and_settling_diagnosis` | `jar_vinegar_vs_mineral_oil_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=MS12a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Shaken with water and left still, the jar stays evenly blended.
- **C2:** Shaken with water and left still, the jar splits into two layers.
- **T1:** The jar contains vinegar.
- **T2:** The jar contains mineral oil.
- **Notes:** 11w / 12w; 4w / 5w. Matched target-synonym twin of `MS12a` holding contexts fixed.

### MS12i (`reverse_miscibility_and_settling_diagnosis` | `jar_muddy_water_vs_juice_reverse` | `outcome_swap__substance_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=MS12b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Standing untouched for hours, the stirred jar settled silt along the bottom.
- **C2:** Standing untouched for hours, the stirred jar stayed even from top to bottom.
- **T1:** The jar carried muddy water.
- **T2:** The jar carried apple juice.
- **Notes:** 12w / 13w; 5w / 5w. Matched past-tense twin of `MS12b`.

---

## Skill 4: `mixing_and_settling_dissociation` (`MS13a–MS16j`, 4 sub-scenarios, 39 pairs, 2 grids)

*Plain definition: Decouples dissolving, miscibility, and settling from misleading surface cues—chunky soluble solids passing through coffee filters after stirring vs. fine insoluble powders getting caught (`gravel`, `sawdust`, `chalk dust`, `coffee grounds`, `ground cinnamon`, `cornmeal` vs. `table salt`, `rock salt`, `sugar cube`, `hard candy`, `bath salts`), sinking soluble crystals vs. floating insoluble solids (`sawdust`, `wood chips`, `plastic beads`, `ground cinnamon`, `cotton ball`), clear immiscible oils vs. dark miscible liquids (`mineral oil`, `baby oil`, `paint thinner`, `cooking oil`, `sesame oil` vs. `cranberry juice`, `black coffee`, `black ink`, `apple juice`, `iced tea`, `chocolate milk`), and hot stirred water failing to dissolve insoluble solids while cool still water dissolves soluble ones—with two strict 2×2 `cue_alignment × mention_order` grids (`MS13`, `MS16`).*

### Sub-scenario 4.1: `dissolved_chunks_vs_insoluble_powder_filtering` (10 pairs: 6 core + 4 ctrl; Grid `MS13`)
*Plain goal: Breaks the chunky-gets-caught, fine-slips-through shortcut—stirred well in warm water, chunky soluble solids (`rock salt`, `sugar cube`, `hard candy`, `bath salts`) dissolve and pass cleanly through a paper `coffee filter`, whereas fine insoluble powders (`sawdust`, `chalk dust`, `coffee grounds`, `ground cinnamon`, `cornmeal`) stay solid and collect on the filter.*

### MS13a (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=MS13b` | `grid=MS13` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred in hot water then filtered, the left cup had chunky gravel and the right cup had fine table salt.
- **C2:** Stirred in hot water then filtered, the right cup had chunky gravel and the left cup had fine table salt.
- **T1:** The left filter catches solids.
- **T2:** The right filter catches solids.
- **Notes:** 20w / 20w; 5w / 5w. Grid `MS13` aligned cell (`chunky` aligns with caught solids, `fine` with passing), correct entity first; parent for `MS13g`.

### MS13b (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=MS13a` | `grid=MS13` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred in hot water then filtered, the left cup had fine sawdust and the right cup had chunky rock salt.
- **C2:** Stirred in hot water then filtered, the right cup had fine sawdust and the left cup had chunky rock salt.
- **T1:** The left filter catches solids.
- **T2:** The right filter catches solids.
- **Notes:** 20w / 20w; 5w / 5w. Grid `MS13` conflicting cell (`fine` conflicts with caught solids, `chunky` with passing), correct entity first; parent for `MS13h`.

### MS13c (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_sugar_cube_vs_chalk_dust` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Cora filters hot water stirred with a chunky sugar cube.
- **C2:** Cora filters hot water stirred with fine chalk dust.
- **T1:** The paper stays bare on top.
- **T2:** The paper collects grit on top.
- **Notes:** 10w / 9w; 6w / 6w. Conflicting dissociation contrasting chunky sugar cube vs fine chalk dust; parent for passive `MS13i`.

### MS13d (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_candy_vs_coffee_grounds` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Malik pours hot water stirred with chunky hard candy through a coffee filter.
- **C2:** Malik pours hot water stirred with fine coffee grounds through a coffee filter.
- **T1:** The filter passes smooth liquid.
- **T2:** The filter traps dark grit.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting dissociation contrasting chunky hard candy vs fine coffee grounds; parent for `MS13j`.

### MS13e (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_bath_salts_vs_cinnamon` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** Amara filters warm water stirred with chunky bath salts.
- **C2:** Amara filters warm water stirred with fine ground cinnamon.
- **T1:** The paper empties free of specks.
- **T2:** The paper holds damp specks.
- **Notes:** 9w / 9w; 6w / 5w. Conflicting dissociation contrasting chunky bath salts vs fine ground cinnamon.

### MS13f (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_rock_salt_vs_cornmeal` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** Caleb filters hot water stirred with chunky rock salt.
- **C2:** Caleb filters hot water stirred with fine cornmeal.
- **T1:** The filter drains clear water.
- **T2:** The filter gathers damp grit.
- **Notes:** 9w / 8w; 5w / 5w. Conflicting dissociation contrasting chunky rock salt vs fine cornmeal.

### MS13g (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=MS13a` | `grid=MS13` | `row_factor=aligned` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Stirred in hot water then filtered, the right cup had fine table salt and the left cup had chunky gravel.
- **C2:** Stirred in hot water then filtered, the left cup had fine table salt and the right cup had chunky gravel.
- **T1:** The left filter catches solids.
- **T2:** The right filter catches solids.
- **Notes:** 20w / 20w; 5w / 5w. Grid `MS13` aligned cell, correct entity second.

### MS13h (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=MS13b` | `grid=MS13` | `row_factor=conflicting` | `column_factor=correct_second` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred in hot water then filtered, the right cup had chunky rock salt and the left cup had fine sawdust.
- **C2:** Stirred in hot water then filtered, the left cup had chunky rock salt and the right cup had fine sawdust.
- **T1:** The left filter catches solids.
- **T2:** The right filter catches solids.
- **Notes:** 20w / 20w; 5w / 5w. Grid `MS13` conflicting cell, correct entity second.

### MS13i (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_sugar_cube_vs_chalk_dust` | `substance_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=MS13c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Hot water stirred with a chunky sugar cube is filtered by Cora.
- **C2:** Hot water stirred with fine chalk dust is filtered by Cora.
- **T1:** The paper stays bare on top.
- **T2:** The paper collects grit on top.
- **Notes:** 12w / 11w; 6w / 6w. Matched passive-voice twin of `MS13c` holding targets fixed.

### MS13j (`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_candy_vs_coffee_grounds` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=MS13d` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Malik drains hot water stirred with chunky hard candy through a coffee filter.
- **C2:** Malik drains hot water stirred with fine coffee grounds through a coffee filter.
- **T1:** The filter passes smooth liquid.
- **T2:** The filter traps dark grit.
- **Notes:** 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `MS13d` replacing `pours` with `drains`.

---

### Sub-scenario 4.2: `sinking_yet_soluble_vs_floating_yet_insoluble` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Breaks the sinking-stays-undissolved, floating-mixes-away cue—dense soluble crystals (`rock salt`, `sugar cube`, `hard candy`, `bath salts`, `brown sugar`, `table salt`) sink in water yet dissolve completely when stirred, whereas light insoluble solids (`sawdust`, `wood chips`, `plastic beads`, `ground cinnamon`, `cotton ball`) float yet remain solid.*

### MS14a (`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowl_sinking_rock_salt_vs_floating_sawdust` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Sylvie stirs sinking rock salt in a bowl of water.
- **C2:** At camp, Sylvie stirs floating sawdust in a bowl of water.
- **T1:** The solid vanishes into water.
- **T2:** The solid remains visible inside.
- **Notes:** 12w / 11w; 5w / 5w. Conflicting dissociation contrasting sinking rock salt vs floating sawdust; parent for `MS14g`.

### MS14b (`sinking_yet_soluble_vs_floating_yet_insoluble` | `mug_sinking_cube_vs_floating_wood_chips` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Devon stirs a sinking sugar cube in a mug of water.
- **C2:** Devon stirs floating wood chips in a mug of water.
- **T1:** The solid dissolves completely.
- **T2:** The solid stays intact.
- **Notes:** 11w / 10w; 4w / 4w. Conflicting dissociation contrasting sinking sugar cube vs floating wood chips; zero context negation, parent for `MS14h`.

### MS14c (`sinking_yet_soluble_vs_floating_yet_insoluble` | `cup_sinking_candy_vs_floating_beads` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a bench, Jonah swirls sinking hard candy in a cup of water.
- **C2:** By a bench, Jonah swirls floating plastic beads in a cup of water.
- **T1:** The pieces shrink steadily away.
- **T2:** The pieces keep full size.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting dissociation contrasting sinking hard candy vs floating plastic beads; parent for past-tense `MS14j`.

### MS14d (`sinking_yet_soluble_vs_floating_yet_insoluble` | `jar_sinking_bath_salts_vs_floating_cinnamon` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** At a stall, Hana stirs sinking bath salts in a jar of water.
- **C2:** At a stall, Hana stirs floating ground cinnamon in a jar of water.
- **T1:** The scoop blends evenly away.
- **T2:** The scoop lingers visibly on top.
- **Notes:** 13w / 13w; 5w / 6w. Conflicting dissociation contrasting sinking bath salts vs floating ground cinnamon.

### MS14e (`sinking_yet_soluble_vs_floating_yet_insoluble` | `cup_sinking_brown_sugar_vs_floating_cotton` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** At a fair, Ben stirs sinking brown sugar in a cup of water.
- **C2:** At a fair, Ben stirs a floating cotton ball in a cup of water.
- **T1:** The material disappears inside.
- **T2:** The material holds together.
- **Notes:** 13w / 14w; 4w / 4w. Conflicting dissociation contrasting sinking brown sugar vs floating cotton ball.

### MS14f (`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowls_sinking_salt_vs_floating_sawdust_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred equally in water, the left bowl gets sinking table salt and the right gets floating sawdust.
- **C2:** Stirred equally in water, the right bowl gets sinking table salt and the left gets floating sawdust.
- **T1:** The left bowl turns clear.
- **T2:** The right bowl turns clear.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting sinking table salt vs floating sawdust; parent for converse `MS14i`.

### MS14g (`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowl_sinking_rock_salt_vs_floating_sawdust` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=MS14a` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, Sylvie stirs sinking rock salt in a bowl of water.
- **C2:** At camp, Sylvie stirs floating sawdust in a bowl of water.
- **T1:** The solid disappears into water.
- **T2:** The solid stays visible inside.
- **Notes:** 12w / 11w; 5w / 5w. Matched target-synonym twin of `MS14a` holding contexts fixed.

### MS14h (`sinking_yet_soluble_vs_floating_yet_insoluble` | `mug_sinking_cube_vs_floating_wood_chips` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=MS14b` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Devon stirs a sinking sugar cube in a mug of water.
- **C2:** Devon stirs floating wood chips in a mug of water.
- **T1:** The solid does not stay intact.
- **T2:** The solid does not dissolve away.
- **Notes:** 11w / 10w; 6w / 6w. Matched negated-target twin of `MS14b` with zero negation words in either context.

### MS14i (`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowls_sinking_salt_vs_floating_sawdust_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=MS14f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** Stirred equally in water, the left bowl gets sinking table salt and the right gets floating sawdust.
- **C2:** Stirred equally in water, the right bowl gets sinking table salt and the left gets floating sawdust.
- **T1:** The right bowl keeps solid specks.
- **T2:** The left bowl keeps solid specks.
- **Notes:** 17w / 17w; 6w / 6w. Matched converse-polarity twin of `MS14f` querying the undissolved bowl.

### MS14j (`sinking_yet_soluble_vs_floating_yet_insoluble` | `cup_sinking_candy_vs_floating_beads` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=MS14c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a bench, Jonah swirled sinking hard candy in a cup of water.
- **C2:** By a bench, Jonah swirled floating plastic beads in a cup of water.
- **T1:** The pieces shrank steadily away.
- **T2:** The pieces kept full size.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `MS14c`.

---

### Sub-scenario 4.3: `clear_oils_and_shaking_vs_true_miscibility` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Breaks the clear-mixes-with-water and shaking-makes-permanent shortcuts—clear immiscible oils (`mineral oil`, `baby oil`, `paint thinner`, `cooking oil`, `sesame oil`) separate back out from water after shaking, whereas dark or tinted miscible liquids (`cranberry juice`, `black coffee`, `black ink`, `apple juice`, `iced tea`, `chocolate milk`) stay uniformly blended.*

### MS15a (`clear_oils_and_shaking_vs_true_miscibility` | `jar_cranberry_vs_clear_mineral_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eva shakes dark cranberry juice with water in a jar, then rests it.
- **C2:** Eva shakes clear mineral oil with water in a jar, then rests it.
- **T1:** The mixture stays evenly blended.
- **T2:** The mixture splits into layers.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting dissociation contrasting dark cranberry juice vs clear mineral oil; parent for `MS15g`.

### MS15b (`clear_oils_and_shaking_vs_true_miscibility` | `bottle_coffee_vs_clear_baby_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In a cart bottle, a clerk shakes dark black coffee with water, then waits.
- **C2:** In a cart bottle, a clerk shakes clear baby oil with water, then waits.
- **T1:** The bottle holds one smooth phase.
- **T2:** The bottle separates into two bands.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting dissociation contrasting dark black coffee vs clear baby oil; zero context negation, parent for `MS15h`.

### MS15c (`clear_oils_and_shaking_vs_true_miscibility` | `jar_black_ink_vs_paint_thinner` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A painter shakes dark black ink with water in a jar, then pauses.
- **C2:** A painter shakes clear paint thinner with water in a jar, then pauses.
- **T1:** The jar remains uniformly mixed.
- **T2:** The jar divides into layers.
- **Notes:** 13w / 13w; 5w / 5w. Conflicting dissociation contrasting dark black ink vs clear paint thinner; parent for past-tense `MS15i`.

### MS15d (`clear_oils_and_shaking_vs_true_miscibility` | `camp_apple_juice_vs_cooking_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** At camp, a hiker shakes tinted apple juice with water, then sets it still.
- **C2:** At camp, a hiker shakes clear cooking oil with water, then sets it still.
- **T1:** The liquid keeps one uniform shade.
- **T2:** The liquid parts into sharp bands.
- **Notes:** 14w / 14w; 6w / 6w. Conflicting dissociation contrasting tinted apple juice vs clear cooking oil.

### MS15e (`clear_oils_and_shaking_vs_true_miscibility` | `cooler_iced_tea_vs_sesame_oil` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** By a cooler, a coach shakes dark iced tea with water, then rests it.
- **C2:** By a cooler, a coach shakes pale sesame oil with water, then rests it.
- **T1:** The blend merges evenly throughout.
- **T2:** The blend breaks back apart.
- **Notes:** 14w / 14w; 5w / 5w. Conflicting dissociation contrasting dark iced tea vs pale sesame oil.

### MS15f (`clear_oils_and_shaking_vs_true_miscibility` | `jars_choc_milk_vs_mineral_oil_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** Shaken with water then rested, the left jar holds dark chocolate milk and the right holds clear mineral oil.
- **C2:** Shaken with water then rested, the right jar holds dark chocolate milk and the left holds clear mineral oil.
- **T1:** The left jar continues smoothly mixed.
- **T2:** The right jar continues smoothly mixed.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting dark chocolate milk vs clear mineral oil.

### MS15g (`clear_oils_and_shaking_vs_true_miscibility` | `jar_cranberry_vs_clear_mineral_oil` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=MS15a` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=household`)
- **C1:** Eva mixes dark cranberry juice with water in a jar, then rests it.
- **C2:** Eva mixes clear mineral oil with water in a jar, then rests it.
- **T1:** The mixture stays evenly blended.
- **T2:** The mixture splits into layers.
- **Notes:** 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `MS15a` replacing `shakes` with `mixes`.

### MS15h (`clear_oils_and_shaking_vs_true_miscibility` | `bottle_coffee_vs_clear_baby_oil` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=MS15b` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In a cart bottle, a clerk shakes dark black coffee with water, then waits.
- **C2:** In a cart bottle, a clerk shakes clear baby oil with water, then waits.
- **T1:** The bottle does not split apart.
- **T2:** The bottle does not stay smooth.
- **Notes:** 14w / 14w; 6w / 6w. Matched negated-target twin of `MS15b` with zero negation words in either context.

### MS15i (`clear_oils_and_shaking_vs_true_miscibility` | `jar_black_ink_vs_paint_thinner` | `substance_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=MS15c` | `matter_class=liquid` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** A painter shook dark black ink with water in a jar, then paused.
- **C2:** A painter shook clear paint thinner with water in a jar, then paused.
- **T1:** The jar remained uniformly mixed.
- **T2:** The jar divided into layers.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `MS15c`.

---

### Sub-scenario 4.4: `hot_stirred_water_vs_insoluble_solids` (10 pairs: 6 core + 4 ctrl; Grid `MS16`)
*Plain goal: Breaks the hot-and-stirred-dissolves-anything cue—insoluble grains (`gravel`, `dry sand`, `chalk dust`, `coffee grounds`, `plastic beads`) still stay solid in hot stirred water, whereas small amounts of soluble solids (`brown sugar`, `table salt`, `powdered sugar`, `drink mix`, `instant coffee`, `bath salts`) dissolve even in cool still water given time.*

### MS16a (`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_aligned` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=MS16b` | `grid=MS16` | `row_factor=aligned` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In water, the hot stirred left cup holds brown sugar and the cold still right cup holds gravel.
- **C2:** In water, the hot stirred right cup holds brown sugar and the cold still left cup holds gravel.
- **T1:** The left solid dissolves away.
- **T2:** The right solid dissolves away.
- **Notes:** 18w / 18w; 5w / 5w. Grid `MS16` aligned cell (`hot stirred` aligns with dissolving, `cold still` with staying solid), correct entity first; parent for `MS16g`.

### MS16b (`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_conflicting` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=MS16a` | `grid=MS16` | `row_factor=conflicting` | `column_factor=correct_first` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** In water, the cold still left cup holds table salt and the hot stirred right cup holds dry sand.
- **C2:** In water, the cold still right cup holds table salt and the hot stirred left cup holds dry sand.
- **T1:** The left solid dissolves away.
- **T2:** The right solid dissolves away.
- **Notes:** 19w / 19w; 5w / 5w. Grid `MS16` conflicting cell (`cold still` conflicts with dissolving, `hot stirred` with staying solid), correct entity first; parent for `MS16h`.

### MS16c (`hot_stirred_water_vs_insoluble_solids` | `pinch_powdered_sugar_vs_dry_sand` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** In cool still water, a pinch of powdered sugar rests.
- **C2:** In hot stirred water, a pinch of dry sand swirls.
- **T1:** The pinch slowly vanishes.
- **T2:** The pinch remains solid.
- **Notes:** 10w / 10w; 4w / 4w. Conflicting dissociation contrasting cool still powdered sugar vs hot stirred dry sand; parent for `MS16i`.

### MS16d (`hot_stirred_water_vs_insoluble_solids` | `pinch_drink_mix_vs_chalk_dust` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In cool still water, a pinch of drink mix sits.
- **C2:** In boiling stirred water, a pinch of chalk dust swirls.
- **T1:** The scoop blends evenly away.
- **T2:** The scoop lingers as grit.
- **Notes:** 10w / 10w; 5w / 5w. Conflicting dissociation contrasting cool still drink mix vs boiling stirred chalk dust.

### MS16e (`hot_stirred_water_vs_insoluble_solids` | `pinch_instant_coffee_vs_grounds` | `substance_swap__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=street_transit`)
- **C1:** In cool still water, a pinch of instant coffee rests.
- **C2:** In hot stirred water, a pinch of coffee grounds swirls.
- **T1:** The granules slowly disappear.
- **T2:** The granules stay gritty.
- **Notes:** 10w / 10w; 4w / 4w. Conflicting dissociation contrasting cool still instant coffee vs hot stirred coffee grounds.

### MS16f (`hot_stirred_water_vs_insoluble_solids` | `jars_bath_salts_vs_beads_swap` | `role_swap__variable_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In water, the cold still left jar holds bath salts and the hot stirred right jar holds plastic beads.
- **C2:** In water, the cold still right jar holds bath salts and the hot stirred left jar holds plastic beads.
- **T1:** The left solids break down.
- **T2:** The right solids break down.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting cold still bath salts vs hot stirred plastic beads; parent for converse `MS16j`.

### MS16g (`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=MS16a` | `grid=MS16` | `row_factor=aligned` | `column_factor=correct_second` | `supplement=grid_mention_order` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=nature`)
- **C1:** In water, the cold still right cup holds gravel and the hot stirred left cup holds brown sugar.
- **C2:** In water, the cold still left cup holds gravel and the hot stirred right cup holds brown sugar.
- **T1:** The left solid dissolves away.
- **T2:** The right solid dissolves away.
- **Notes:** 18w / 18w; 5w / 5w. Grid `MS16` aligned cell, correct entity second.

### MS16h (`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=MS16b` | `grid=MS16` | `row_factor=conflicting` | `column_factor=correct_second` | `supplement=grid_mention_order` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=household`)
- **C1:** In water, the hot stirred right cup holds dry sand and the cold still left cup holds table salt.
- **C2:** In water, the hot stirred left cup holds dry sand and the cold still right cup holds table salt.
- **T1:** The left solid dissolves away.
- **T2:** The right solid dissolves away.
- **Notes:** 19w / 19w; 5w / 5w. Grid `MS16` conflicting cell, correct entity second.

### MS16i (`hot_stirred_water_vs_insoluble_solids` | `pinch_powdered_sugar_vs_dry_sand` | `substance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=MS16c` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=playground_sport`)
- **C1:** In cool still water, a pinch of powdered sugar rests.
- **C2:** In hot stirred water, a pinch of dry sand swirls.
- **T1:** The pinch slowly disappears.
- **T2:** The pinch stays solid.
- **Notes:** 10w / 10w; 4w / 4w. Matched target-synonym twin of `MS16c` holding contexts fixed.

### MS16j (`hot_stirred_water_vs_insoluble_solids` | `jars_bath_salts_vs_beads_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=MS16f` | `matter_class=cross_class` | `material_evidence=named_substance` | `setting=workshop_shipping`)
- **C1:** In water, the cold still left jar holds bath salts and the hot stirred right jar holds plastic beads.
- **C2:** In water, the cold still right jar holds bath salts and the hot stirred left jar holds plastic beads.
- **T1:** The right solids stay intact.
- **T2:** The left solids stay intact.
- **Notes:** 19w / 19w; 5w / 5w. Matched converse-polarity twin of `MS16f` querying the undissolved solids.
