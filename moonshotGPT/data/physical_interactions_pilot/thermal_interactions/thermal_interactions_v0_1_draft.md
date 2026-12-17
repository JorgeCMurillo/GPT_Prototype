# Thermal interactions family draft — v0.3 (151 pairs: 74 core + 77 matched controls)

Source draft for `thermal_interactions`, Family 4 of 5 families in the `physical_interactions_pilot` domain (`applied_forces`, `collisions_and_reciprocity`, `friction`, `thermal_interactions`, `attraction_and_repulsion`).

- **Weighting:** `domain (physical_interactions) → family (thermal_interactions, 1/5) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Atomic, 1-step qualitative **heat transfer, temperature change, grounded thermal barriers/exposure, phase changes, rubbing heat, and thermal capacity/rate** in everyday settings (kitchens, drinks, ice/water, sunlight/shade, heaters/campfires, fans/breezes, lids/thermoses/blankets, rubbing hands).
- **Explicit boundary exclusions:**
  - **No unstated material-conductivity trivia** (`metal vs. wood/ceramic/foam` spoons/cups) → deferred to `material_properties` later. Family 4 stays strictly on **grounded barriers & exposure** (`covered/lidded/wrapped/insulated` vs. `open/bare`, `sunlight` vs. `shade`, `blowing/fan` vs. `still`, `close` vs. `far`).
  - **No mechanical motion, impact, or friction-drag/grip outcomes** → covered in Families 1–3 (rubbing here tests *warming* only, never stopping distance or grip).
  - **No chemical reactions or cooking chemistry** (burning, baking reactions, rusting) — purely physical heating, cooling, and reversible phase changes.
  - **No quantitative temperatures, numbers, units, or formulas** — qualitative only (`boiling`, `scalding`, `hot`, `warm`, `lukewarm`, `cool`, `cold`, `icy`, `frozen`).
  - **No magnetic/electric forces** → deferred to Family 5 (`attraction_and_repulsion`).
  - **No compass/cardinal directions (`east`/`west`/`north`/`south`)** → left to `spatial_benchmark`.
- **Scene minimalism & length caps:** Core baselines and `reverse_diagnostic`s use strictly **1 object + 1 medium/environment** (at most 1 actor, zero bystanders or extra props); a 2nd entity/medium is added only when structurally required (`two_body_heat_exchange`, exact word-bag `variable_swap` binding controls, and Skill 5 `cue_alignment` grids). Contexts `<= 20` words (`|C1 - C2| <= 2`, aiming for uncluttered 8–14w contrasts); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas; natural negative context phrasing allowed where idiomatic (never paired with `target_form=negated` to avoid negation-matching shortcuts); 1-step; see the pair-level review labels.
- **Diagnostic ladder:** Pair plain everyday `lexical_baseline` and `simple_baseline` items with matched exact word-bag `variable_swap` binding controls, `reverse_diagnostic` pairs, and `cue_alignment` dissociation grids, using natural object-first wording in core targets paired with explicit heat-flow / thermal phrasing via `target_synonym`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `heat_flow_and_equilibrium` | `warming_and_cooling_direction`, `two_body_heat_exchange`, `reverse_thermal_environment_inference` | Drafted | `TH01a–TH03i` | 36 *(15 core + 21 ctrl)* |
| `heat_transfer_modes_and_barriers` | `barriers_and_insulation`, `convection_and_airflow`, `radiation_and_proximity`, `reverse_transfer_inference` | Drafted | `TH04a–TH07h` | 30 *(17 core + 13 ctrl)* |
| `phase_changes_and_rubbing_heat` | `melting_and_freezing`, `evaporation_and_condensation`, `rubbing_and_frictional_warming`, `reverse_phase_inference` | Drafted | `TH08a–TH11h` | 30 *(17 core + 13 ctrl)* |
| `thermal_rates_and_capacity` | `temperature_gap_rate`, `volume_and_surface_area`, `reverse_rate_or_capacity_inference` | Drafted | `TH12a–TH14h` | 26 *(13 core + 13 ctrl)* |
| `thermal_dissociation` | `insulation_keeps_cold_cold`, `relative_temperature_direction`, `amount_vs_temperature` | Drafted | `TH15a–TH17i` | 29 *(12 core + 17 ctrl)* |
| **Total** | **17 sub-scenarios** | | | **151 *(74 core + 77 ctrl)*** |

The additional mention-order controls are `TH16i`, `TH16j`, `TH17h`, `TH17i`. They share their parent scenes’ weights.

## Base matched linguistic & wording control slices (73 pairs, including 7 target clause reversals)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, or skill weights.

- **`cue_alignment × mention_order` (2×2 grid on identical targets, `insulation_keeps_cold_cold`):**
  - Aligned, warmer jug first: `TH15a` | Aligned, warmer jug second: `TH15e`
  - Conflicting, warmer jug first: `TH15b` | Conflicting, warmer jug second: `TH15f`
- **`cue_alignment` (`aligned` ↔ `conflicting` on identical targets):** `TH16a↔TH16b` (`relative_temperature_direction`), `TH17a↔TH17b` (`amount_vs_temperature`)
- **`target_clause_order`** pairs `TH02a↔TH02j`, `TH02b↔TH02k`, `TH02c↔TH02l`, `TH02d↔TH02m`, `TH02f↔TH02n` and `TH02h↔TH02o`. Both targets reverse their two simultaneous outcomes. Each keeps its original words, context and answer key. The last two pairs keep the passive and synonym contexts respectively. The seventh link `TH02p↔TH02q` puts cream first in both contexts. Together with `TH02a↔TH02j`, this crosses context order and outcome order in one scene.
- **`mention_order` / `clause_order` (10 matched pairs, 2 per skill):** `TH01e↔TH01f`, `TH03e↔TH03g`, `TH04d↔TH04e`, `TH07e↔TH07f`, `TH08d↔TH08e`, `TH11e↔TH11f`, `TH12d↔TH12e`, `TH14d↔TH14e`, `TH15a↔TH15e`, `TH15b↔TH15f`
- **`target_polarity` (`primary` ↔ `converse`, 10 matched pairs, 2 per skill):** `TH02e↔TH02g`, `TH03e↔TH03i`, `TH05d↔TH05e`, `TH06d↔TH06e`, `TH09d↔TH09e`, `TH10d↔TH10e`, `TH13e↔TH13f`, `TH14d↔TH14f`, `TH15b↔TH15g`, `TH16b↔TH16f`
- **`context_voice` (`active` ↔ `passive`, 5 matched pairs, 1 per skill):** `TH02a↔TH02f`, `TH05c↔TH05f`, `TH08b↔TH08f`, `TH12b↔TH12f`, `TH16c↔TH16e`
- **`synonym_predicate` (10 matched pairs, 2 per skill):** `TH01a↔TH01g`, `TH02a↔TH02h`, `TH04a↔TH04f`, `TH05b↔TH05g`, `TH08a↔TH08g`, `TH10b↔TH10f`, `TH12a↔TH12g`, `TH13a↔TH13g`, `TH16c↔TH16g`, `TH17c↔TH17e`
- **`target_synonym` (10 matched pairs, 2 per skill):** `TH01b↔TH01h`, `TH03a↔TH03h`, `TH04b↔TH04g`, `TH06a↔TH06f`, `TH09a↔TH09f`, `TH09b↔TH09g`, `TH12a↔TH12h`, `TH13b↔TH13h`, `TH15c↔TH15i`, `TH17d↔TH17f`
- **`target_form` (`affirmative` ↔ `negated`, 10 matched pairs, 2 per skill):** `TH01a↔TH01i`, `TH02c↔TH02i`, `TH05a↔TH05h`, `TH07a↔TH07g`, `TH10a↔TH10g`, `TH11a↔TH11g`, `TH13a↔TH13i`, `TH14b↔TH14g`, `TH15c↔TH15h`, `TH17d↔TH17g`
- **`tense` (`present` ↔ `past`, 10 matched pairs, 2 per skill):** `TH01c↔TH01j`, `TH03c↔TH03f`, `TH05c↔TH05i`, `TH07b↔TH07h`, `TH08c↔TH08h`, `TH11c↔TH11h`, `TH13c↔TH13j`, `TH14a↔TH14h`, `TH15d↔TH15j`, `TH16d↔TH16h`

---

## Skill 1: `heat_flow_and_equilibrium` (`TH01a–TH03i`, 3 sub-scenarios, 36 pairs)

*Plain definition: Tests whether the model understands the direction of spontaneous heat flow and thermal equilibrium—objects in hotter surroundings warm up, objects in cooler surroundings cool down, and two bodies at different temperatures shift toward each other when they touch or mix.*

### Sub-scenario 1.1: `warming_and_cooling_direction` (10 pairs: 5 core + 5 ctrl)
*Plain goal: A single object placed in hotter surroundings warms up, while the same object placed in cooler surroundings cools down as it moves toward the temperature of its environment.*

### TH01a (`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | `environment_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid`)
- **C1:** A lukewarm glass jar rests in a basin of hot water.
- **C2:** A lukewarm glass jar rests in a basin of cold water.
- **T1:** The jar warms up.
- **T2:** The jar cools down.
- **Notes:** 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word environment temperature contrast (`hot` ↔ `cold`) and strictly 1 object + 1 water medium.

### TH01b (`warming_and_cooling_direction` | `jug_cellar_vs_greenhouse` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Maya carries a lukewarm jug of cider into a cold cellar. She leaves it there.
- **C2:** Maya carries a lukewarm jug of cider into a hot greenhouse. She leaves it there.
- **T1:** The cider in the jug turns colder.
- **T2:** The cider in the jug turns hotter.
- **Notes:** 15w / 15w; 7w / 7w. Two-sentence direct scene testing cooling in a cold room vs. warming in a hot room; paired with explicit heat-flow wording in `TH01h`.

### TH01c (`warming_and_cooling_direction` | `milk_bottle_icy_vs_hot_bath` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Fresh from the counter, a lukewarm milk bottle stands in an icy bath.
- **C2:** Fresh from the counter, a lukewarm milk bottle stands in a hot bath.
- **T1:** The milk inside grows colder.
- **T2:** The milk inside grows warmer.
- **Notes:** 13w / 13w; 5w / 5w. Non-human kitchen scene with fronted modifier opener and strictly 1 object + 1 bath medium; parent for past-tense `TH01j`.

### TH01d (`warming_and_cooling_direction` | `bowl_attic_vs_garage` | `environment_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** A lukewarm stoneware bowl rests on a shelf in a hot attic.
- **C2:** A lukewarm stoneware bowl rests on a shelf in a cold garage.
- **T1:** The stoneware bowl heats up.
- **T2:** The stoneware bowl chills down.
- **Notes:** 12w / 12w; 5w / 5w. Everyday household scene with strictly 1 object + 1 surrounding air space and varied target verbs (`heats up` / `chills down`).

### TH01e (`warming_and_cooling_direction` | `cans_hot_cold_stone_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=solid`)
- **C1:** The lukewarm green can sits on hot stone while the lukewarm yellow can sits on cold stone.
- **C2:** The lukewarm yellow can sits on hot stone while the lukewarm green can sits on cold stone.
- **T1:** The green can warms up.
- **T2:** The yellow can warms up.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag `while`-clause swap in both contexts and targets isolating surface-to-can role binding.

### TH01f (`warming_and_cooling_direction` | `cans_hot_cold_stone_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=TH01e` | `medium=solid`)
- **C1:** The lukewarm yellow can sits on cold stone while the lukewarm green can sits on hot stone.
- **C2:** The lukewarm green can sits on cold stone while the lukewarm yellow can sits on hot stone.
- **T1:** The green can warms up.
- **T2:** The yellow can warms up.
- **Notes:** 17w / 17w; 5w / 5w. Strict mention-order twin of `TH01e`, preserving every word while naming the queried hot-stone can second.

### TH01g (`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | `environment_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH01a` | `medium=liquid`)
- **C1:** A tepid glass jar sits in a pan of steaming water.
- **C2:** A tepid glass jar sits in a pan of icy water.
- **T1:** The jar warms up.
- **T2:** The jar cools down.
- **Notes:** 11w / 11w; 4w / 4w. Matched context-wording synonym twin of `TH01a` (`lukewarm ... rests ... basin ... hot/cold` ↔ `tepid ... sits ... pan ... steaming/icy`), holding targets fixed.

### TH01h (`warming_and_cooling_direction` | `jug_cellar_vs_greenhouse` | `environment_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH01b` | `medium=liquid`)
- **C1:** Maya carries a lukewarm jug of cider into a cold cellar. She leaves it there.
- **C2:** Maya carries a lukewarm jug of cider into a hot greenhouse. She leaves it there.
- **T1:** Heat flows from the jug into the air.
- **T2:** Heat flows from the air into the jug.
- **Notes:** 15w / 15w; 8w / 8w. Matched target-synonym twin of `TH01b`, pairing everyday cooling/warming phrasing with explicit heat-flow direction phrasing.

### TH01i (`warming_and_cooling_direction` | `jar_hot_vs_cold_water` | `environment_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TH01a` | `medium=liquid`)
- **C1:** A lukewarm glass jar rests in a basin of hot water.
- **C2:** A lukewarm glass jar rests in a basin of cold water.
- **T1:** The jar does not cool down.
- **T2:** The jar does not warm up.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `TH01a`, holding contexts fixed with zero negation in the contexts.

### TH01j (`warming_and_cooling_direction` | `milk_bottle_icy_vs_hot_bath` | `environment_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TH01c` | `medium=liquid`)
- **C1:** Fresh from the counter, a lukewarm milk bottle stood in an icy bath.
- **C2:** Fresh from the counter, a lukewarm milk bottle stood in a hot bath.
- **T1:** The milk inside grew colder.
- **T2:** The milk inside grew warmer.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `TH01c`.

---

### Sub-scenario 1.2: `two_body_heat_exchange` (17 pairs: 5 core + 12 ctrl)
*Plain goal: When two objects or liquids at different temperatures touch or mix, they shift toward a shared middle temperature—the hotter one cools down while the cooler one warms up.*

### TH02a (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `target_clause_order=original` | `medium=liquid` | `grid=spoon_context_by_outcome` | `row_factor=spoon` | `column_factor=spoon`)
- **C1:** Eli dips a hot porcelain spoon into a bowl of cold cream.
- **C2:** Eli dips a cold porcelain spoon into a bowl of hot cream.
- **T1:** The spoon cools while the cream warms.
- **T2:** The spoon warms while the cream cools.
- **Notes:** 12w / 12w. 7w / 7w. Solid-in-liquid two-body lexical baseline with exact temperature swap; active-voice parent for `TH02f` and `TH02h`.

### TH02b (`two_body_heat_exchange` | `tea_poured_into_milk` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `target_clause_order=original` | `medium=liquid`)
- **C1:** Pouring slowly, Ana adds hot tea to a cup of cold milk.
- **C2:** Pouring slowly, Ana adds cold tea to a cup of hot milk.
- **T1:** The tea loses warmth as the milk gains warmth.
- **T2:** The tea gains warmth as the milk loses warmth.
- **Notes:** 12w / 12w; 9w / 9w. Liquid-liquid mixing scene with fronted modifier opener testing mutual shift toward equilibrium.

### TH02c (`two_body_heat_exchange` | `potato_set_on_plate` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `target_clause_order=original` | `medium=solid`)
- **C1:** Ben sets a hot baked potato directly onto a cold ceramic plate.
- **C2:** Ben sets a cold baked potato directly onto a hot ceramic plate.
- **T1:** The potato cools down and the plate warms up.
- **T2:** The potato warms up and the plate cools down.
- **Notes:** 12w / 12w; 9w / 9w. Solid-on-solid everyday kitchen contact scene; parent for negated-target `TH02i`.

### TH02d (`two_body_heat_exchange` | `palm_pressed_on_tile` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `target_clause_order=original` | `medium=solid`)
- **C1:** A warm palm presses firmly against a cold clay tile.
- **C2:** A cold palm presses firmly against a warm clay tile.
- **T1:** The palm turns cooler while the tile turns warmer.
- **T2:** The palm turns warmer while the tile turns cooler.
- **Notes:** 10w / 10w; 9w / 9w. Direct skin-object thermal exchange with matched material across contexts and no conductivity contrast.

### TH02e (`two_body_heat_exchange` | `bricks_pressed_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=solid`)
- **C1:** Two bricks rest pressed together. The white brick is hot and the black brick is cold.
- **C2:** Two bricks rest pressed together. The black brick is hot and the white brick is cold.
- **T1:** The black brick gains warmth.
- **T2:** The white brick gains warmth.
- **Notes:** 16w / 16w; 5w / 5w. Two-sentence exact word-bag swap querying the second-mentioned cold brick that gains warmth from contact.

### TH02f (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TH02a` | `target_clause_order=original` | `medium=liquid`)
- **C1:** A hot porcelain spoon is dipped into a bowl of cold cream by Eli.
- **C2:** A cold porcelain spoon is dipped into a bowl of hot cream by Eli.
- **T1:** The spoon cools while the cream warms.
- **T2:** The spoon warms while the cream cools.
- **Notes:** 14w / 14w; 7w / 7w. Matched passive-voice twin of `TH02a`, holding targets fixed.

### TH02g (`two_body_heat_exchange` | `bricks_pressed_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TH02e` | `medium=solid`)
- **C1:** Two bricks rest pressed together. The white brick is hot and the black brick is cold.
- **C2:** Two bricks rest pressed together. The black brick is hot and the white brick is cold.
- **T1:** The white brick loses warmth.
- **T2:** The black brick loses warmth.
- **Notes:** 16w / 16w; 5w / 5w. Matched `target_polarity` twin of `TH02e`, querying the hot brick that loses warmth on identical contexts.

### TH02h (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH02a` | `target_clause_order=original` | `medium=liquid`)
- **C1:** Eli lowers a heated porcelain spoon into a dish of chilled cream.
- **C2:** Eli lowers a chilled porcelain spoon into a dish of heated cream.
- **T1:** The spoon cools while the cream warms.
- **T2:** The spoon warms while the cream cools.
- **Notes:** 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH02a` (`dips ... hot ... bowl ... cold` ↔ `lowers ... heated ... dish ... chilled`), holding targets fixed.

### TH02i (`two_body_heat_exchange` | `potato_set_on_plate` | `temperature_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TH02c` | `medium=solid`)
- **C1:** Ben sets a hot baked potato directly onto a cold ceramic plate.
- **C2:** Ben sets a cold baked potato directly onto a hot ceramic plate.
- **T1:** The potato does not gain warmth from the plate.
- **T2:** The potato does not lose warmth to the plate.
- **Notes:** 12w / 12w; 9w / 9w. Matched negated-target twin of `TH02c`, holding contexts fixed with zero negation in the contexts.

### TH02j (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=TH02a` | `medium=liquid` | `grid=spoon_context_by_outcome` | `row_factor=spoon` | `column_factor=cream`)
- **C1:** Eli dips a hot porcelain spoon into a bowl of cold cream.
- **C2:** Eli dips a cold porcelain spoon into a bowl of hot cream.
- **T1:** The cream warms while the spoon cools.
- **T2:** The cream cools while the spoon warms.
- **Notes:** 12w / 12w. 7w / 7w. 7w / 7w. Matched to `TH02a`. The cream comes first in both outcomes.

### TH02k (`two_body_heat_exchange` | `tea_poured_into_milk` | `temperature_swap__concept_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=TH02b` | `medium=liquid`)
- **C1:** Pouring slowly, Ana adds hot tea to a cup of cold milk.
- **C2:** Pouring slowly, Ana adds cold tea to a cup of hot milk.
- **T1:** The milk gains warmth as the tea loses warmth.
- **T2:** The milk loses warmth as the tea gains warmth.
- **Notes:** 12w / 12w. 9w / 9w. Matched to `TH02b`. The milk comes first in both outcomes.

### TH02l (`two_body_heat_exchange` | `potato_set_on_plate` | `temperature_swap__concept_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=TH02c` | `medium=solid`)
- **C1:** Ben sets a hot baked potato directly onto a cold ceramic plate.
- **C2:** Ben sets a cold baked potato directly onto a hot ceramic plate.
- **T1:** The plate warms up and the potato cools down.
- **T2:** The plate cools down and the potato warms up.
- **Notes:** 12w / 12w. 9w / 9w. Matched to `TH02c`. The plate comes first in both outcomes.

### TH02m (`two_body_heat_exchange` | `palm_pressed_on_tile` | `temperature_swap__concept_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=TH02d` | `medium=solid`)
- **C1:** A warm palm presses firmly against a cold clay tile.
- **C2:** A cold palm presses firmly against a warm clay tile.
- **T1:** The tile turns warmer while the palm turns cooler.
- **T2:** The tile turns cooler while the palm turns warmer.
- **Notes:** 10w / 10w. 9w / 9w. Matched to `TH02d`. The tile comes first in both outcomes.

### TH02n (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=TH02f` | `medium=liquid`)
- **C1:** A hot porcelain spoon is dipped into a bowl of cold cream by Eli.
- **C2:** A cold porcelain spoon is dipped into a bowl of hot cream by Eli.
- **T1:** The cream warms while the spoon cools.
- **T2:** The cream cools while the spoon warms.
- **Notes:** 14w / 14w. 7w / 7w. Matched to `TH02f`. The cream comes first with the passive context unchanged.

### TH02o (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=TH02h` | `medium=liquid`)
- **C1:** Eli lowers a heated porcelain spoon into a dish of chilled cream.
- **C2:** Eli lowers a chilled porcelain spoon into a dish of heated cream.
- **T1:** The cream warms while the spoon cools.
- **T2:** The cream cools while the spoon warms.
- **Notes:** 12w / 12w. 7w / 7w. Matched to `TH02h`. The cream comes first with the alternate wording unchanged.

### TH02p (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `grid=spoon_context_by_outcome` | `row_factor=cream` | `column_factor=spoon` | `medium=liquid` | `control=context_order` | `matched=TH02a` | `target_clause_order=original`)
- **C1:** Into a bowl of cold cream, Eli dips a hot porcelain spoon.
- **C2:** Into a bowl of hot cream, Eli dips a cold porcelain spoon.
- **T1:** The spoon cools while the cream warms.
- **T2:** The spoon warms while the cream cools.
- **Notes:** 12w / 12w. 7w / 7w. Name the cream first in the context. The hotter object cools and the colder object warms.

### TH02q (`two_body_heat_exchange` | `spoon_dipped_in_cream` | `temperature_swap__concept_swap` | `forward` | `grid=spoon_context_by_outcome` | `row_factor=cream` | `column_factor=cream` | `medium=liquid` | `control=target_clause_order` | `matched=TH02p` | `target_clause_order=reversed`)
- **C1:** Into a bowl of cold cream, Eli dips a hot porcelain spoon.
- **C2:** Into a bowl of hot cream, Eli dips a cold porcelain spoon.
- **T1:** The cream warms while the spoon cools.
- **T2:** The cream cools while the spoon warms.
- **Notes:** 12w / 12w. 7w / 7w. Name the cream first in the context. The hotter object cools and the colder object warms.

---

### Sub-scenario 1.3: `reverse_thermal_environment_inference` (9 pairs: 5 core + 4 ctrl)
*Plain goal: Working backward—observing whether a resting object warms up or cools down reveals whether its surrounding room, air, water, or surface is hotter or colder than the object, with zero environment temperature cues in the context.*

### TH03a (`reverse_thermal_environment_inference` | `soup_kitchen_air_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** A lukewarm bowl of soup sits in a kitchen and steadily loses warmth.
- **C2:** A lukewarm bowl of soup sits in a kitchen and steadily gains warmth.
- **T1:** The kitchen air is cooler than the soup.
- **T2:** The kitchen air is warmer than the soup.
- **Notes:** 13w / 13w; 8w / 8w. Single-object reverse diagnostic with zero room-temperature cues in context; paired with explicit heat-flow wording in `TH03h`.

### TH03b (`reverse_thermal_environment_inference` | `ladle_pot_broth_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Nora dips a lukewarm ladle into a pot of broth. The ladle quickly chills.
- **C2:** Nora dips a lukewarm ladle into a pot of broth. The ladle quickly heats up.
- **T1:** The broth in the pot is cold.
- **T2:** The broth in the pot is hot.
- **Notes:** 14w / 15w; 7w / 7w. Two-sentence liquid-bath reverse diagnostic with zero verbatim word echo between outcome (`chills` / `heats up`) and target (`cold` / `hot`).

### TH03c (`reverse_thermal_environment_inference` | `cup_locker_air_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas`)
- **C1:** Left alone inside a closed locker, a lukewarm ceramic cup drops in temperature.
- **C2:** Left alone inside a closed locker, a lukewarm ceramic cup rises in temperature.
- **T1:** The locker air is colder than the cup.
- **T2:** The locker air is hotter than the cup.
- **Notes:** 13w / 13w; 8w / 8w. Fronted-modifier reverse diagnostic inferring relative air temperature directly from temperature drop vs. rise; parent for past-tense `TH03f`.

### TH03d (`reverse_thermal_environment_inference` | `roll_tray_surface_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=solid`)
- **C1:** A lukewarm bread roll lies on a metal tray and steadily chills down.
- **C2:** A lukewarm bread roll lies on a metal tray and steadily heats up.
- **T1:** The metal tray is chilly.
- **T2:** The metal tray is hot.
- **Notes:** 13w / 13w; 5w / 5w. Single-object solid-surface reverse diagnostic with strictly 1 object + 1 tray and zero tray-temperature cues in context.

### TH03e (`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas`)
- **C1:** Two equally warm mugs stand in separate rooms: the tan cools down, the gray warms up.
- **C2:** Two equally warm mugs stand in separate rooms: the gray cools down, the tan warms up.
- **T1:** The tan mug's room is colder.
- **T2:** The gray mug's room is colder.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring the colder room from cooling vs. warming outcomes.

### TH03f (`reverse_thermal_environment_inference` | `cup_locker_air_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TH03c` | `medium=gas`)
- **C1:** Left alone inside a closed locker, a lukewarm ceramic cup dropped in temperature.
- **C2:** Left alone inside a closed locker, a lukewarm ceramic cup rose in temperature.
- **T1:** The locker air was colder than the cup.
- **T2:** The locker air was hotter than the cup.
- **Notes:** 13w / 13w; 8w / 8w. Matched past-tense twin of `TH03c`.

### TH03g (`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=TH03e` | `medium=gas`)
- **C1:** Two equally warm mugs stand in separate rooms: the gray warms up, the tan cools down.
- **C2:** Two equally warm mugs stand in separate rooms: the tan warms up, the gray cools down.
- **T1:** The tan mug's room is colder.
- **T2:** The gray mug's room is colder.
- **Notes:** 16w / 16w; 6w / 6w. Matched clause-order twin of `TH03e`, preserving exact word bag while naming the queried colder room second.

### TH03h (`reverse_thermal_environment_inference` | `soup_kitchen_air_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH03a` | `medium=liquid`)
- **C1:** A lukewarm bowl of soup sits in a kitchen and steadily loses warmth.
- **C2:** A lukewarm bowl of soup sits in a kitchen and steadily gains warmth.
- **T1:** Heat is flowing from the soup into the room.
- **T2:** Heat is flowing from the room into the soup.
- **Notes:** 13w / 13w; 9w / 9w. Matched target-synonym twin of `TH03a`, pairing everyday relative-temperature phrasing with explicit heat-flow direction phrasing.

### TH03i (`reverse_thermal_environment_inference` | `mugs_rooms_temp_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=TH03e` | `medium=gas`)
- **C1:** Two equally warm mugs stand in separate rooms: the tan cools down, the gray warms up.
- **C2:** Two equally warm mugs stand in separate rooms: the gray cools down, the tan warms up.
- **T1:** The gray mug's room is warmer.
- **T2:** The tan mug's room is warmer.
- **Notes:** 16w / 16w; 6w / 6w. Matched `target_polarity` twin of `TH03e`, querying the warmer room on identical contexts.


---

## Skill 2: `heat_transfer_modes_and_barriers` (`TH04a–TH07h`, 4 sub-scenarios, 30 pairs)

*Plain definition: Tests whether the model understands the three everyday ways heat moves and how grounded barriers slow it—lids, mitts, curtains, and insulated sleeves block heat transfer; moving air, rising steam, and stirring speed it up via convection; and direct sunlight or standing close to a fire transfers radiant heat across open space.*

### Sub-scenario 2.1: `barriers_and_insulation` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Grounded thermal barriers (lids, padded oven mitts, drawn curtains, insulated sleeves) slow heat transfer across solids, liquids, and gases compared to open or bare exposure, with zero unstated material-conductivity contrasts.*

### TH04a (`barriers_and_insulation` | `stew_lidded_vs_open` | `barrier_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid`)
- **C1:** A lidded pot of hot stew sits in a chilly kitchen.
- **C2:** An open pot of hot stew sits in a chilly kitchen.
- **T1:** The stew cools down slowly.
- **T2:** The stew cools down quickly.
- **Notes:** 11w / 11w; 5w / 5w. Plain everyday lexical baseline with 1-word barrier contrast (`lidded` ↔ `open`) and non-comparative cooling targets.

### TH04b (`barriers_and_insulation` | `tray_mitt_vs_bare_hand` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Leo lifts a hot baking tray with a padded oven mitt.
- **C2:** Leo lifts a hot baking tray with his bare right hand.
- **T1:** Leo's hand stays cool for a while.
- **T2:** Leo's hand feels intense heat right away.
- **Notes:** 11w / 11w; 7w / 7w. Direct solid-to-solid conductive barrier scene pairing padded mitt vs. bare hand; parent for explicit thermal-transfer `TH04g`.

### TH04c (`barriers_and_insulation` | `room_curtains_vs_bare_window` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** In a warm room, thick curtains cover a cold glass window.
- **C2:** In a warm room, no curtains cover a cold glass window.
- **T1:** The warm room holds its heat well.
- **T2:** The warm room loses its heat quickly.
- **Notes:** 11w / 11w; 7w / 7w. Fronted-modifier indoor air-retention barrier scene using natural negative context phrasing (`no curtains`) against thick curtain shielding.

### TH04d (`barriers_and_insulation` | `cocoa_sleeve_bare_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid`)
- **C1:** Two identical cups of equally hot cocoa sit in chilly air; Maya's has an insulated sleeve and Eli's sits bare.
- **C2:** Two identical cups of equally hot cocoa sit in chilly air; Eli's has an insulated sleeve and Maya's sits bare.
- **T1:** Maya's cocoa stays warm longer.
- **T2:** Eli's cocoa stays warm longer.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag semicolon swap isolating insulated-sleeve binding across two identical cocoa cups.

### TH04e (`barriers_and_insulation` | `cocoa_sleeve_bare_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=TH04d` | `medium=liquid`)
- **C1:** Two identical cups of equally hot cocoa sit in chilly air; Eli's sits bare and Maya's has an insulated sleeve.
- **C2:** Two identical cups of equally hot cocoa sit in chilly air; Maya's sits bare and Eli's has an insulated sleeve.
- **T1:** Maya's cocoa stays warm longer.
- **T2:** Eli's cocoa stays warm longer.
- **Notes:** 20w / 20w; 5w / 5w. Strict mention-order twin of `TH04d`, preserving every word while naming the queried insulated cup second.

### TH04f (`barriers_and_insulation` | `stew_lidded_vs_open` | `barrier_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH04a` | `medium=liquid`)
- **C1:** A covered pot of steaming stew rests in a cold kitchen.
- **C2:** A lidless pot of steaming stew rests in a cold kitchen.
- **T1:** The stew cools down slowly.
- **T2:** The stew cools down quickly.
- **Notes:** 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `TH04a` (`lidded/open ... hot ... sits ... chilly` ↔ `covered/lidless ... steaming ... rests ... cold`), holding targets fixed.

### TH04g (`barriers_and_insulation` | `tray_mitt_vs_bare_hand` | `barrier_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH04b` | `medium=solid`)
- **C1:** Leo lifts a hot baking tray with a padded oven mitt.
- **C2:** Leo lifts a hot baking tray with his bare right hand.
- **T1:** Thermal energy transfers slowly into Leo's hand.
- **T2:** Thermal energy transfers rapidly into Leo's hand.
- **Notes:** 11w / 11w; 7w / 7w. Matched target-synonym twin of `TH04b`, pairing everyday hand sensation with explicit thermal-energy transfer rate phrasing.

---

### Sub-scenario 2.2: `convection_and_airflow` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Moving fluids—blowing across food, outdoor breezes, stirring liquids, and rising warm air/steam—carry heat away or deliver warmth much faster than still air or unstirred liquid.*

### TH05a (`convection_and_airflow` | `soup_blowing_vs_still_air` | `airflow_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=gas`)
- **C1:** Maya blows steadily across a spoonful of hot soup.
- **C2:** Maya holds a spoonful of hot soup in still air.
- **T1:** The soup cools down quickly.
- **T2:** The soup cools down slowly.
- **Notes:** 9w / 10w; 5w / 5w. Everyday forced-convection lexical baseline contrasting steady blowing against still air; parent for negated-target `TH05h`.

### TH05b (`convection_and_airflow` | `palm_above_vs_beside_kettle` | `position_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** Sam holds his palm just above a steaming kettle of tea.
- **C2:** Sam holds his palm just beside a steaming kettle of tea.
- **T1:** Sam's palm warms up quickly.
- **T2:** Sam's palm warms up slowly.
- **Notes:** 11w / 11w; 5w / 5w. Natural buoyancy convection scene with 1-word spatial contrast (`above` ↔ `beside`) at matched proximity; parent for `TH05g`.

### TH05c (`convection_and_airflow` | `chowder_stirred_vs_still` | `motion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Ben stirs a bowl of hot chowder steadily in a cool kitchen.
- **C2:** Ben leaves a bowl of hot chowder still in a cool kitchen.
- **T1:** The chowder loses its heat rapidly.
- **T2:** The chowder loses its heat gradually.
- **Notes:** 12w / 12w; 6w / 6w. Liquid-convection stirring scene with non-comparative rate targets; active-voice parent for `TH05f` and past-tense `TH05i`.

### TH05d (`convection_and_airflow` | `pies_breeze_still_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas`)
- **C1:** Two equally hot matching pies cool outdoors. The red sits in still air while the blue sits in a breeze.
- **C2:** Two equally hot matching pies cool outdoors. The blue sits in still air while the red sits in a breeze.
- **T1:** The blue pie cools down faster.
- **T2:** The red pie cools down faster.
- **Notes:** 20w / 20w; 6w / 6w. Two-sentence `while`-clause exact word-bag swap querying the second-mentioned pie sitting in a breeze.

### TH05e (`convection_and_airflow` | `pies_breeze_still_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TH05d` | `medium=gas`)
- **C1:** Two equally hot matching pies cool outdoors. The red sits in still air while the blue sits in a breeze.
- **C2:** Two equally hot matching pies cool outdoors. The blue sits in still air while the red sits in a breeze.
- **T1:** The red pie stays hot longer.
- **T2:** The blue pie stays hot longer.
- **Notes:** 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `TH05d`, querying the still-air pie that stays hot longer on identical contexts.

### TH05f (`convection_and_airflow` | `chowder_stirred_vs_still` | `motion_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TH05c` | `medium=liquid`)
- **C1:** A bowl of hot chowder is stirred steadily in a cool kitchen by Ben.
- **C2:** A bowl of hot chowder is left still in a cool kitchen by Ben.
- **T1:** The chowder loses its heat rapidly.
- **T2:** The chowder loses its heat gradually.
- **Notes:** 14w / 14w; 6w / 6w. Matched passive-voice twin of `TH05c`, holding targets fixed.

### TH05g (`convection_and_airflow` | `palm_above_vs_beside_kettle` | `position_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH05b` | `medium=gas`)
- **C1:** Sam keeps his hand right over a boiling kettle of tea.
- **C2:** Sam keeps his hand right next to a boiling kettle of tea.
- **T1:** Sam's palm warms up quickly.
- **T2:** Sam's palm warms up slowly.
- **Notes:** 11w / 12w; 5w / 5w. Matched context-wording synonym twin of `TH05b` (`holds his palm just above/beside ... steaming` ↔ `keeps his hand right over/next to ... boiling`), holding targets fixed.

### TH05h (`convection_and_airflow` | `soup_blowing_vs_still_air` | `airflow_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TH05a` | `medium=gas`)
- **C1:** Maya blows steadily across a spoonful of hot soup.
- **C2:** Maya holds a spoonful of hot soup in still air.
- **T1:** The soup does not cool slowly.
- **T2:** The soup does not cool quickly.
- **Notes:** 9w / 10w; 6w / 6w. Matched negated-target twin of `TH05a`, holding contexts fixed with zero negation in the contexts.

### TH05i (`convection_and_airflow` | `chowder_stirred_vs_still` | `motion_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TH05c` | `medium=liquid`)
- **C1:** Ben stirred a bowl of hot chowder steadily in a cool kitchen.
- **C2:** Ben left a bowl of hot chowder still in a cool kitchen.
- **T1:** The chowder lost its heat rapidly.
- **T2:** The chowder lost its heat gradually.
- **Notes:** 12w / 12w; 6w / 6w. Matched past-tense twin of `TH05c`.

---

### Sub-scenario 2.3: `radiation_and_proximity` (6 pairs: 4 core + 2 ctrl)
*Plain goal: Radiant heat travels across open space without touching—direct sunlight warms an object much more strongly than shade, and sitting close to a glowing heater or campfire warms much more than sitting far away.*

### TH06a (`radiation_and_proximity` | `bench_sunlight_vs_shade` | `exposure_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=solid`)
- **C1:** A cool stone bench sits outdoors in direct midday sunlight.
- **C2:** A cool stone bench sits outdoors in deep tree shade.
- **T1:** The stone bench warms up quickly.
- **T2:** The stone bench stays cool.
- **Notes:** 10w / 10w; 6w / 5w. Outdoor radiant-heating lexical baseline contrasting direct sunlight against shade; paired with explicit radiant-heat wording in `TH06f`.

### TH06b (`radiation_and_proximity` | `eli_close_vs_far_heater` | `proximity_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** Eli sits close to a glowing space heater. The room around him is cool.
- **C2:** Eli sits far from a glowing space heater. The room around him is cool.
- **T1:** Eli senses strong warmth from the heater.
- **T2:** Eli senses faint warmth from the heater.
- **Notes:** 14w / 14w; 7w / 7w. Two-sentence indoor radiant-proximity scene with 2-word contrast (`close to` ↔ `far from`) and zero contact.

### TH06c (`radiation_and_proximity` | `lemonade_sun_vs_shade` | `exposure_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Out on the lawn, a chilled pitcher of lemonade sits in bright sun.
- **C2:** Out on the lawn, a chilled pitcher of lemonade sits in deep shade.
- **T1:** The lemonade warms up rapidly.
- **T2:** The lemonade warms up slowly.
- **Notes:** 13w / 13w; 5w / 5w. Fronted-modifier liquid-in-sunlight scene with non-comparative warming targets.

### TH06d (`radiation_and_proximity` | `campfire_close_far_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas`)
- **C1:** Around a glowing campfire, Ana sits close to the flames and Leo sits far from the flames.
- **C2:** Around a glowing campfire, Leo sits close to the flames and Ana sits far from the flames.
- **T1:** Ana receives stronger heat.
- **T2:** Leo receives stronger heat.
- **Notes:** 17w / 17w; 4w / 4w. Fronted-modifier `and`-clause exact word-bag swap isolating radiant-proximity binding across two campers.

### TH06e (`radiation_and_proximity` | `campfire_close_far_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TH06d` | `medium=gas`)
- **C1:** Around a glowing campfire, Ana sits close to the flames and Leo sits far from the flames.
- **C2:** Around a glowing campfire, Leo sits close to the flames and Ana sits far from the flames.
- **T1:** Leo receives weaker heat.
- **T2:** Ana receives weaker heat.
- **Notes:** 17w / 17w; 4w / 4w. Matched `target_polarity` twin of `TH06d`, querying the farther camper who receives weaker heat on identical contexts.

### TH06f (`radiation_and_proximity` | `bench_sunlight_vs_shade` | `exposure_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH06a` | `medium=solid`)
- **C1:** A cool stone bench sits outdoors in direct midday sunlight.
- **C2:** A cool stone bench sits outdoors in deep tree shade.
- **T1:** Radiant heat from the sun warms the bench.
- **T2:** Radiant heat from the sun misses the bench.
- **Notes:** 10w / 10w; 8w / 8w. Matched target-synonym twin of `TH06a`, pairing everyday sun warming with explicit `radiant heat` phrasing and zero C→T lexical echo.

---

### Sub-scenario 2.4: `reverse_transfer_inference` (8 pairs: 5 core + 3 ctrl)
*Plain goal: Working backward—observing how quickly an object warms or cools reveals whether it is covered vs. open, in sunlight vs. shade, in moving vs. still air, or close vs. far from a heat source, with zero barrier or exposure cues in the context.*

### TH07a (`reverse_transfer_inference` | `broth_pot_cover_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** A pot of hot broth sits on a cool counter. It holds its heat well.
- **C2:** A pot of hot broth sits on a cool counter. It loses its heat fast.
- **T1:** The pot is covered.
- **T2:** The pot is open.
- **Notes:** 15w / 15w; 4w / 4w. Two-sentence reverse barrier diagnostic with minimal 1-word target contrast (`covered` ↔ `open`) and zero cover cues in context; parent for `TH07g`.

### TH07b (`reverse_transfer_inference` | `chair_sun_shade_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=solid`)
- **C1:** A cool porch chair sits outdoors at noon. It grows hot to the touch.
- **C2:** A cool porch chair sits outdoors at noon. It stays cool to the touch.
- **T1:** The chair sits in sunlight.
- **T2:** The chair sits in shade.
- **Notes:** 14w / 14w; 5w / 5w. Two-sentence reverse radiation diagnostic inferring sunlight vs. shade purely from warming; parent for past-tense `TH07h`.

### TH07c (`reverse_transfer_inference` | `oatmeal_airflow_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas`)
- **C1:** A dish of hot oatmeal sits by an open porch window and cools down fast.
- **C2:** A dish of hot oatmeal sits by an open porch window and cools down slowly.
- **T1:** The air around the oatmeal is moving.
- **T2:** The air around the oatmeal is still.
- **Notes:** 15w / 15w; 7w / 7w. Single-object reverse airflow diagnostic with 1-word target contrast (`moving` ↔ `still`) and zero device/appliance confounds.

### TH07d (`reverse_transfer_inference` | `nora_fire_distance_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas`)
- **C1:** With a fire lit outdoors, Nora notices intense warmth.
- **C2:** With a fire lit outdoors, Nora notices faint warmth.
- **T1:** Nora sits close to the fire.
- **T2:** Nora sits far from the fire.
- **Notes:** 9w / 9w; 6w / 6w. Fronted-modifier reverse radiant-proximity diagnostic inferring close vs. far distance directly from noticed warmth.

### TH07e (`reverse_transfer_inference` | `coffee_mugs_lid_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid`)
- **C1:** One of two hot coffee mugs has a lid; Ana's stays hot while Ben's cools fast.
- **C2:** One of two hot coffee mugs has a lid; Ben's stays hot while Ana's cools fast.
- **T1:** Ana's mug has the lid.
- **T2:** Ben's mug has the lid.
- **Notes:** 16w / 16w; 5w / 5w. Semicolon exact word-bag swap reverse diagnostic uniquely isolating which mug has the lid from cooling speed.

### TH07f (`reverse_transfer_inference` | `coffee_mugs_lid_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=TH07e` | `medium=liquid`)
- **C1:** One of two hot coffee mugs has a lid; Ben's cools fast while Ana's stays hot.
- **C2:** One of two hot coffee mugs has a lid; Ana's cools fast while Ben's stays hot.
- **T1:** Ana's mug has the lid.
- **T2:** Ben's mug has the lid.
- **Notes:** 16w / 16w; 5w / 5w. Matched clause-order twin of `TH07e`, preserving exact word bag while naming the queried lidded mug second.

### TH07g (`reverse_transfer_inference` | `broth_pot_cover_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=TH07a` | `medium=liquid`)
- **C1:** A pot of hot broth sits on a cool counter. It holds its heat well.
- **C2:** A pot of hot broth sits on a cool counter. It loses its heat fast.
- **T1:** The pot is not open.
- **T2:** The pot is not covered.
- **Notes:** 15w / 15w; 5w / 5w. Matched negated-target twin of `TH07a`, holding contexts fixed with zero negation in the contexts.

### TH07h (`reverse_transfer_inference` | `chair_sun_shade_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TH07b` | `medium=solid`)
- **C1:** A cool porch chair sat outdoors at noon. It grew hot to the touch.
- **C2:** A cool porch chair sat outdoors at noon. It stayed cool to the touch.
- **T1:** The chair sat in sunlight.
- **T2:** The chair sat in shade.
- **Notes:** 14w / 14w; 5w / 5w. Matched past-tense twin of `TH07b`.


---

## Skill 3: `phase_changes_and_rubbing_heat` (`TH08a–TH11h`, 4 sub-scenarios, 30 pairs)

*Plain definition: Tests whether the model understands reversible physical phase changes and mechanical-to-thermal warming—heating melts solids and speeds boiling or evaporation, cooling freezes liquids and condenses warm humid vapor onto cold surfaces, and brisk rubbing warms contacting surfaces without testing mechanical drag or grip.*

### Sub-scenario 3.1: `melting_and_freezing` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Heating melts everyday solids (butter, beeswax, frozen pops) into liquids, while cooling below freezing turns liquids (apple juice) solid—strictly physical reversible state changes.*

### TH08a (`melting_and_freezing` | `butter_hot_vs_cold_pan` | `temperature_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=solid`)
- **C1:** A firm pat of butter sits inside a hot frying pan.
- **C2:** A firm pat of butter sits inside a cold frying pan.
- **T1:** The butter melts into a liquid.
- **T2:** The butter stays a firm solid.
- **Notes:** 11w / 11w; 6w / 6w. Everyday melting lexical baseline with 1-word temperature contrast (`hot` ↔ `cold`) and strictly 1 object + 1 surface; parent for `TH08g`.

### TH08b (`melting_and_freezing` | `juice_freezing_vs_warm_night` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Nora leaves a shallow tray of apple juice outdoors all night in bitter cold.
- **C2:** Nora leaves a shallow tray of apple juice outdoors all night in warm weather.
- **T1:** The apple juice freezes solid.
- **T2:** The apple juice stays liquid.
- **Notes:** 14w / 14w; 5w / 5w. Contrast bitter cold and warm weather over a full night. See the passive version in `TH08f`.

### TH08c (`melting_and_freezing` | `beeswax_hot_vs_cold_dish` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Eli sets a chunk of solid beeswax in a hot dish. He leaves it there.
- **C2:** Eli sets a chunk of solid beeswax in a cold dish. He leaves it there.
- **T1:** The beeswax softens and melts.
- **T2:** The beeswax stays hard and solid.
- **Notes:** 15w / 15w; 5w / 6w. Two-sentence non-water melting scene with purely reversible solid-liquid change; parent for past-tense `TH08h`.

### TH08d (`melting_and_freezing` | `pops_cold_hot_air_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=solid`)
- **C1:** Two identical frozen pops start equally cold; the red sits in cold air and the blue sits in hot air.
- **C2:** Two identical frozen pops start equally cold; the blue sits in cold air and the red sits in hot air.
- **T1:** The blue pop melts first.
- **T2:** The red pop melts first.
- **Notes:** 20w / 20w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned frozen pop placed in hot air.

### TH08e (`melting_and_freezing` | `pops_cold_hot_air_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=TH08d` | `medium=solid`)
- **C1:** Two identical frozen pops start equally cold; the blue sits in hot air and the red sits in cold air.
- **C2:** Two identical frozen pops start equally cold; the red sits in hot air and the blue sits in cold air.
- **T1:** The blue pop melts first.
- **T2:** The red pop melts first.
- **Notes:** 20w / 20w; 5w / 5w. Strict mention-order twin of `TH08d`, preserving every word while naming the queried hot-air pop first.

### TH08f (`melting_and_freezing` | `juice_freezing_vs_warm_night` | `temperature_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TH08b` | `medium=liquid`)
- **C1:** A shallow tray of apple juice is left outdoors all night in bitter cold by Nora.
- **C2:** A shallow tray of apple juice is left outdoors all night in warm weather by Nora.
- **T1:** The apple juice freezes solid.
- **T2:** The apple juice stays liquid.
- **Notes:** 16w / 16w; 5w / 5w. Matched passive-voice twin of `TH08b`, holding targets fixed.

### TH08g (`melting_and_freezing` | `butter_hot_vs_cold_pan` | `temperature_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH08a` | `medium=solid`)
- **C1:** A solid pat of butter rests inside a heated skillet.
- **C2:** A solid pat of butter rests inside a chilled skillet.
- **T1:** The butter melts into a liquid.
- **T2:** The butter stays a firm solid.
- **Notes:** 10w / 10w; 6w / 6w. Matched context-wording synonym twin of `TH08a` (`firm ... sits ... hot/cold frying pan` ↔ `solid ... rests ... heated/chilled skillet`), holding targets fixed.

### TH08h (`melting_and_freezing` | `beeswax_hot_vs_cold_dish` | `temperature_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TH08c` | `medium=solid`)
- **C1:** Eli set a chunk of solid beeswax in a hot dish. He left it there.
- **C2:** Eli set a chunk of solid beeswax in a cold dish. He left it there.
- **T1:** The beeswax softened and melted.
- **T2:** The beeswax stayed hard and solid.
- **Notes:** 15w / 15w; 5w / 6w. Matched past-tense twin of `TH08c`.

---

### Sub-scenario 3.2: `evaporation_and_condensation` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Heat speeds evaporation, drying, and boiling into steam, while warm humid air or steam condenses into liquid droplets on a cold surface.*

### TH09a (`evaporation_and_condensation` | `shirt_hot_vs_cold_room` | `temperature_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid`)
- **C1:** A wet linen shirt hangs indoors in a hot dry room.
- **C2:** A wet linen shirt hangs indoors in a cold dry room.
- **T1:** The shirt dries out quickly.
- **T2:** The shirt dries out slowly.
- **Notes:** 11w / 11w; 5w / 5w. Drying lexical baseline holding room dryness fixed while contrasting hot vs. cold air; paired with explicit `evaporates` wording in `TH09f`.

### TH09b (`evaporation_and_condensation` | `pitcher_chilled_vs_warm_humid` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** A chilled glass pitcher of lemonade sits in warm humid air.
- **C2:** A warm glass pitcher of lemonade sits in warm humid air.
- **T1:** The outer glass turns damp with droplets.
- **T2:** The outer glass stays dry and clear.
- **Notes:** 11w / 11w; 7w / 7w. Everyday surface-condensation scene with 1-word temperature contrast (`chilled` ↔ `warm`); paired with explicit `condenses` wording in `TH09g`.

### TH09c (`evaporation_and_condensation` | `broth_hot_vs_cold_burner` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Ana leaves an open pot of cool broth on a lit hot burner for a while.
- **C2:** Ana leaves an open pot of cool broth on a burner with no heat for a while.
- **T1:** The broth boils and sends up steam.
- **T2:** The broth stays calm and still.
- **Notes:** 16w / 17w; 7w / 6w. Boiling and vaporization scene using natural negative phrasing (`with no heat`) and non-water liquid (`broth`).

### TH09d (`evaporation_and_condensation` | `cups_icy_warm_condensation_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas`)
- **C1:** Two glass cups sit in warm steamy air; the tan cup is icy while the gray cup is warm.
- **C2:** Two glass cups sit in warm steamy air; the gray cup is icy while the tan cup is warm.
- **T1:** Wet droplets form on the tan cup.
- **T2:** Wet droplets form on the gray cup.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag `while`-clause swap isolating which cup condenses droplets from warm steamy air.

### TH09e (`evaporation_and_condensation` | `cups_icy_warm_condensation_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TH09d` | `medium=gas`)
- **C1:** Two glass cups sit in warm steamy air; the tan cup is icy while the gray cup is warm.
- **C2:** Two glass cups sit in warm steamy air; the gray cup is icy while the tan cup is warm.
- **T1:** The gray cup stays dry outside.
- **T2:** The tan cup stays dry outside.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `TH09d`, querying the warm cup that stays dry on identical contexts.

### TH09f (`evaporation_and_condensation` | `shirt_hot_vs_cold_room` | `temperature_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH09a` | `medium=liquid`)
- **C1:** A wet linen shirt hangs indoors in a hot dry room.
- **C2:** A wet linen shirt hangs indoors in a cold dry room.
- **T1:** Moisture evaporates from the shirt rapidly.
- **T2:** Moisture evaporates from the shirt slowly.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym twin of `TH09a`, pairing everyday `dries out` phrasing with explicit `evaporates` phrasing.

### TH09g (`evaporation_and_condensation` | `pitcher_chilled_vs_warm_humid` | `temperature_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH09b` | `medium=gas`)
- **C1:** A chilled glass pitcher of lemonade sits in warm humid air.
- **C2:** A warm glass pitcher of lemonade sits in warm humid air.
- **T1:** Air moisture condenses on the outer glass.
- **T2:** Air moisture stays vapor around the glass.
- **Notes:** 11w / 11w; 7w / 7w. Matched target-synonym twin of `TH09b`, pairing everyday droplet phrasing with explicit `condenses` / `vapor` phrasing.

---

### Sub-scenario 3.3: `rubbing_and_frictional_warming` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Brisk rubbing turns motion into warmth at contacting surfaces, whereas holding the same surfaces still leaves them cool—testing warming only, never grip or stopping distance.*

### TH10a (`rubbing_and_frictional_warming` | `palms_rubbed_vs_still` | `motion_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=solid`)
- **C1:** Out in the cold, Maya rubs her bare palms briskly together.
- **C2:** Out in the cold, Maya holds her bare palms still together.
- **T1:** Maya's palms warm up.
- **T2:** Maya's palms stay cold.
- **Notes:** 11w / 11w; 4w / 4w. Fronted-modifier frictional-warming lexical baseline contrasting brisk rubbing against holding still; parent for negated-target `TH10g`.

### TH10b (`rubbing_and_frictional_warming` | `block_rubbed_vs_resting` | `motion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Leo rubs a flat wooden block briskly across a rough wooden board.
- **C2:** Leo rests a flat wooden block still on a rough wooden board.
- **T1:** The bottom of the block warms up.
- **T2:** The bottom of the block stays cool.
- **Notes:** 12w / 12w; 7w / 7w. Object-on-surface rubbing scene testing warming with matched wood-on-wood materials and zero mechanical drag outcome; parent for `TH10f`.

### TH10c (`rubbing_and_frictional_warming` | `coin_rubbed_vs_still_pad` | `motion_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Ben rubs a smooth coin rapidly against a felt pad.
- **C2:** Ben presses a smooth coin against a felt pad without rubbing it.
- **T1:** The coin grows warm.
- **T2:** The coin stays cool.
- **Notes:** 10w / 12w; 4w / 4w. Frictional-warming scene using natural negative phrasing (`without rubbing it`) with matched materials across contexts.

### TH10d (`rubbing_and_frictional_warming` | `hands_rub_still_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=solid`)
- **C1:** Out in chilly air, Ana holds her hands still and Nora rubs her hands briskly.
- **C2:** Out in chilly air, Nora holds her hands still and Ana rubs her hands briskly.
- **T1:** Nora's hands warm up.
- **T2:** Ana's hands warm up.
- **Notes:** 15w / 15w; 4w / 4w. Fronted-modifier `and`-clause exact word-bag swap querying the second-mentioned actor rubbing her hands.

### TH10e (`rubbing_and_frictional_warming` | `hands_rub_still_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TH10d` | `medium=solid`)
- **C1:** Out in chilly air, Ana holds her hands still and Nora rubs her hands briskly.
- **C2:** Out in chilly air, Nora holds her hands still and Ana rubs her hands briskly.
- **T1:** Ana's hands stay chilly.
- **T2:** Nora's hands stay chilly.
- **Notes:** 15w / 15w; 4w / 4w. Matched `target_polarity` twin of `TH10d`, querying the actor holding her hands still on identical contexts.

### TH10f (`rubbing_and_frictional_warming` | `block_rubbed_vs_resting` | `motion_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH10b` | `medium=solid`)
- **C1:** Leo slides a flat wooden block rapidly over a coarse wooden board.
- **C2:** Leo leaves a flat wooden block motionless on a coarse wooden board.
- **T1:** The bottom of the block warms up.
- **T2:** The bottom of the block stays cool.
- **Notes:** 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH10b` (`rubs ... briskly across / rests ... still ... rough` ↔ `slides ... rapidly over / leaves ... motionless ... coarse`), holding targets fixed.

### TH10g (`rubbing_and_frictional_warming` | `palms_rubbed_vs_still` | `motion_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TH10a` | `medium=solid`)
- **C1:** Out in the cold, Maya rubs her bare palms briskly together.
- **C2:** Out in the cold, Maya holds her bare palms still together.
- **T1:** Maya's palms do not stay cold.
- **T2:** Maya's palms do not warm up.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `TH10a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 3.4: `reverse_phase_inference` (8 pairs: 5 core + 3 ctrl)
*Plain goal: Working backward—observing melting, freezing, rapid drying, or condensation reveals whether a surface, object, or room is hot/warm vs. cold/freezing, with zero temperature cues in the context.*

### TH11a (`reverse_phase_inference` | `chocolate_counter_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=solid`)
- **C1:** A square of firm chocolate rests on a counter and melts into a puddle.
- **C2:** A square of firm chocolate rests on a counter and stays firm and solid.
- **T1:** The counter is warm.
- **T2:** The counter is cool.
- **Notes:** 14w / 14w; 4w / 4w. Single-object reverse melting diagnostic with zero surface-temperature cues in context; parent for negated-target `TH11g`.

### TH11b (`reverse_phase_inference` | `jar_steamy_kitchen_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas`)
- **C1:** Sitting in a steamy kitchen, a sealed glass jar gets covered in wet droplets.
- **C2:** Sitting in a steamy kitchen, a sealed glass jar stays dry on the outside.
- **T1:** The jar is cold.
- **T2:** The jar is warm.
- **Notes:** 14w / 14w; 4w / 4w. Fronted-modifier reverse condensation diagnostic inferring jar temperature purely from surface droplets vs. staying dry.

### TH11c (`reverse_phase_inference` | `orange_juice_porch_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** A bowl of orange juice sits on a porch overnight and turns solid.
- **C2:** A bowl of orange juice sits on a porch overnight and stays liquid.
- **T1:** The porch air is freezing.
- **T2:** The porch air is warm.
- **Notes:** 13w / 13w; 5w / 5w. Single-object reverse freezing diagnostic with zero verbatim echo between outcome (`turns solid` / `stays liquid`) and target (`freezing` / `warm`); parent for `TH11h`.

### TH11d (`reverse_phase_inference` | `scarf_attic_drying_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** A wet wool scarf hangs inside a dry attic. It dries out very fast.
- **C2:** A wet wool scarf hangs inside a dry attic. It dries out very slowly.
- **T1:** The attic air is hot.
- **T2:** The attic air is cold.
- **Notes:** 14w / 14w; 5w / 5w. Two-sentence reverse evaporation diagnostic holding attic dryness fixed and inferring air temperature from drying speed.

### TH11e (`reverse_phase_inference` | `wax_trays_melting_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=solid`)
- **C1:** Two identical room-temperature wax blocks sit on separate trays: the green melts quickly, the yellow stays hard.
- **C2:** Two identical room-temperature wax blocks sit on separate trays: the yellow melts quickly, the green stays hard.
- **T1:** The green block's tray is hotter.
- **T2:** The yellow block's tray is hotter.
- **Notes:** 17w / 17w; 6w / 6w. Exact word-bag colon swap reverse diagnostic inferring the hotter tray from wax melting.

### TH11f (`reverse_phase_inference` | `wax_trays_melting_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=TH11e` | `medium=solid`)
- **C1:** Two identical room-temperature wax blocks sit on separate trays: the yellow stays hard, the green melts quickly.
- **C2:** Two identical room-temperature wax blocks sit on separate trays: the green stays hard, the yellow melts quickly.
- **T1:** The green block's tray is hotter.
- **T2:** The yellow block's tray is hotter.
- **Notes:** 17w / 17w; 6w / 6w. Matched clause-order twin of `TH11e`, preserving exact word bag while naming the queried hotter tray second.

### TH11g (`reverse_phase_inference` | `chocolate_counter_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=TH11a` | `medium=solid`)
- **C1:** A square of firm chocolate rests on a counter and melts into a puddle.
- **C2:** A square of firm chocolate rests on a counter and stays firm and solid.
- **T1:** The counter is not cool.
- **T2:** The counter is not warm.
- **Notes:** 14w / 14w; 5w / 5w. Matched negated-target twin of `TH11a`, holding contexts fixed with zero negation in the contexts.

### TH11h (`reverse_phase_inference` | `orange_juice_porch_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TH11c` | `medium=liquid`)
- **C1:** A bowl of orange juice sat on a porch overnight and turned solid.
- **C2:** A bowl of orange juice sat on a porch overnight and stayed liquid.
- **T1:** The porch air was freezing.
- **T2:** The porch air was warm.
- **Notes:** 13w / 13w; 5w / 5w. Matched past-tense twin of `TH11c`.


---

## Skill 4: `thermal_rates_and_capacity` (`TH12a–TH14h`, 3 sub-scenarios, 26 pairs)

*Plain definition: Tests whether the model understands what controls how fast an object heats up, cools down, or melts—larger temperature gaps drive faster change, smaller volumes and spread-out or crushed portions change temperature faster than large volumes or compact chunks, and observed speeds reveal the underlying volume, shape, or temperature gap.*

### Sub-scenario 4.1: `temperature_gap_rate` (8 pairs: 4 core + 4 ctrl)
*Plain goal: When heat flows in the same direction, a larger temperature gap between an object and its surroundings drives faster cooling, warming, or melting than a smaller gap.*

### TH12a (`temperature_gap_rate` | `cider_freezing_vs_mild_air` | `gap_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid`)
- **C1:** A mug of hot cider sits in freezing winter air.
- **C2:** A mug of hot cider sits in mild autumn air.
- **T1:** The cider cools down rapidly.
- **T2:** The cider cools down gradually.
- **Notes:** 10w / 10w; 5w / 5w. Cooling-rate lexical baseline where both environments are cooler than hot cider and only temperature gap varies; parent for `TH12g` and `TH12h`.

### TH12b (`temperature_gap_rate` | `ice_hot_vs_lukewarm_pan` | `gap_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Maya sets a cold ice cube in a hot frying pan.
- **C2:** Maya sets a cold ice cube in a lukewarm frying pan.
- **T1:** The ice cube melts rapidly.
- **T2:** The ice cube melts slowly.
- **Notes:** 11w / 11w; 5w / 5w. Melting-rate baseline where both pans are above freezing and only the temperature gap changes (`hot` ↔ `lukewarm`); active-voice parent for `TH12f`.

### TH12c (`temperature_gap_rate` | `pitcher_sauna_vs_mild_room` | `gap_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** Nora brings a cold stone pitcher into a hot sauna. She checks it later.
- **C2:** Nora brings a cold stone pitcher into a mildly warm room. She checks it later.
- **T1:** The pitcher gains warmth rapidly.
- **T2:** The pitcher gains warmth slowly.
- **Notes:** 14w / 15w; 5w / 5w. Two-sentence warming-rate scene where both rooms are warmer than the cold pitcher and larger gap speeds warming.

### TH12d (`temperature_gap_rate` | `soup_mild_icy_air_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid`)
- **C1:** Matching bowls of equally hot soup cool; the white sits in mild air and the black sits in icy air.
- **C2:** Matching bowls of equally hot soup cool; the black sits in mild air and the white sits in icy air.
- **T1:** The black bowl cools faster.
- **T2:** The white bowl cools faster.
- **Notes:** 20w / 20w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned bowl facing the larger temperature gap in icy air.

### TH12e (`temperature_gap_rate` | `soup_mild_icy_air_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=TH12d` | `medium=liquid`)
- **C1:** Matching bowls of equally hot soup cool; the black sits in icy air and the white sits in mild air.
- **C2:** Matching bowls of equally hot soup cool; the white sits in icy air and the black sits in mild air.
- **T1:** The black bowl cools faster.
- **T2:** The white bowl cools faster.
- **Notes:** 20w / 20w; 5w / 5w. Strict mention-order twin of `TH12d`, preserving every word while naming the queried icy-air bowl first.

### TH12f (`temperature_gap_rate` | `ice_hot_vs_lukewarm_pan` | `gap_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TH12b` | `medium=solid`)
- **C1:** A cold ice cube is set in a hot frying pan by Maya.
- **C2:** A cold ice cube is set in a lukewarm frying pan by Maya.
- **T1:** The ice cube melts rapidly.
- **T2:** The ice cube melts slowly.
- **Notes:** 13w / 13w; 5w / 5w. Matched passive-voice twin of `TH12b`, holding targets fixed.

### TH12g (`temperature_gap_rate` | `cider_freezing_vs_mild_air` | `gap_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH12a` | `medium=liquid`)
- **C1:** A cup of steaming cider rests in frigid winter air.
- **C2:** A cup of steaming cider rests in cool autumn air.
- **T1:** The cider cools down rapidly.
- **T2:** The cider cools down gradually.
- **Notes:** 10w / 10w; 5w / 5w. Matched context-wording synonym twin of `TH12a` (`mug ... hot ... sits ... freezing/mild` ↔ `cup ... steaming ... rests ... frigid/cool`), holding targets fixed.

### TH12h (`temperature_gap_rate` | `cider_freezing_vs_mild_air` | `gap_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH12a` | `medium=liquid`)
- **C1:** A mug of hot cider sits in freezing winter air.
- **C2:** A mug of hot cider sits in mild autumn air.
- **T1:** Heat leaves the cider at a rapid rate.
- **T2:** Heat leaves the cider at a gentle rate.
- **Notes:** 10w / 10w; 8w / 8w. Matched target-synonym twin of `TH12a`, pairing everyday cooling speed with explicit heat-loss rate phrasing.

---

### Sub-scenario 4.2: `volume_and_surface_area` (10 pairs: 5 core + 5 ctrl)
*Plain goal: Smaller volumes and spread-out or crushed portions warm, cool, or melt faster than large volumes or compact chunks of the same substance.*

### TH13a (`volume_and_surface_area` | `broth_cup_vs_pot` | `volume_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid`)
- **C1:** A tiny cup of hot broth sits in a cool kitchen.
- **C2:** A huge pot of hot broth sits in a cool kitchen.
- **T1:** The broth cools down quickly.
- **T2:** The broth cools down slowly.
- **Notes:** 11w / 11w; 5w / 5w. Volume-based cooling lexical baseline contrasting a tiny cup against a huge pot; parent for `TH13g` and negated-target `TH13i`.

### TH13b (`volume_and_surface_area` | `ice_crushed_vs_solid_block` | `surface_area_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Eli crushes an ice block and scatters the chips in one layer across a warm tray.
- **C2:** Eli sets an ice block on a warm tray and leaves it in one piece.
- **T1:** The ice melts rapidly.
- **T2:** The ice melts slowly.
- **Notes:** 16w / 15w; 4w / 4w. Same-mass surface-area scene holding total ice amount fixed while contrasting crushed chips against one solid cube; parent for `TH13h`.

### TH13c (`volume_and_surface_area` | `gravy_plate_vs_mug` | `surface_area_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Ana pours a ladle of hot gravy into a wide shallow plate. She leaves it to cool.
- **C2:** Ana pours a ladle of hot gravy into a tall narrow mug. She leaves it to cool.
- **T1:** The gravy cools down quickly.
- **T2:** The gravy cools down slowly.
- **Notes:** 17w / 17w; 5w / 5w. Two-sentence same-portion liquid surface-area scene holding volume fixed at one ladle; parent for past-tense `TH13j`.

### TH13d (`volume_and_surface_area` | `radiator_tiny_room_vs_hall` | `volume_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** Set to steady heat, a warm radiator runs inside a tiny cold room.
- **C2:** Set to steady heat, a warm radiator runs inside a huge cold hall.
- **T1:** The air inside warms up quickly.
- **T2:** The air inside warms up slowly.
- **Notes:** 13w / 13w; 6w / 6w. Fronted-modifier gas-volume heating scene contrasting a tiny room against a huge hall under identical steady heat input.

### TH13e (`volume_and_surface_area` | `milk_pots_size_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid`)
- **C1:** Matching pots of equally cool milk sit over equal flames. The tan holds little and the gray holds a lot.
- **C2:** Matching pots of equally cool milk sit over equal flames. The gray holds little and the tan holds a lot.
- **T1:** The tan pot boils first.
- **T2:** The gray pot boils first.
- **Notes:** 20w / 20w; 5w / 5w. Only the amount of milk differs between pots heated over equal flames.

### TH13f (`volume_and_surface_area` | `milk_pots_size_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=TH13e` | `medium=liquid`)
- **C1:** Matching pots of equally cool milk sit over equal flames. The tan holds little and the gray holds a lot.
- **C2:** Matching pots of equally cool milk sit over equal flames. The gray holds little and the tan holds a lot.
- **T1:** The gray pot boils later.
- **T2:** The tan pot boils later.
- **Notes:** 20w / 20w; 5w / 5w. Converse of `TH13e`. The pot with more milk boils later.

### TH13g (`volume_and_surface_area` | `broth_cup_vs_pot` | `volume_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH13a` | `medium=liquid`)
- **C1:** A small mug of steaming broth rests in a chilly kitchen.
- **C2:** A large kettle of steaming broth rests in a chilly kitchen.
- **T1:** The broth cools down quickly.
- **T2:** The broth cools down slowly.
- **Notes:** 11w / 11w; 5w / 5w. Matched context-wording synonym twin of `TH13a` (`tiny cup/huge pot ... hot ... sits ... cool` ↔ `small mug/large kettle ... steaming ... rests ... chilly`), holding targets fixed.

### TH13h (`volume_and_surface_area` | `ice_crushed_vs_solid_block` | `surface_area_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH13b` | `medium=solid`)
- **C1:** Eli crushes an ice block and scatters the chips in one layer across a warm tray.
- **C2:** Eli sets an ice block on a warm tray and leaves it in one piece.
- **T1:** The ice absorbs heat from the tray rapidly.
- **T2:** The ice absorbs heat from the tray slowly.
- **Notes:** 16w / 15w; 8w / 8w. Matched target-synonym twin of `TH13b`, pairing everyday melting speed with explicit heat-absorption rate phrasing.

### TH13i (`volume_and_surface_area` | `broth_cup_vs_pot` | `volume_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TH13a` | `medium=liquid`)
- **C1:** A tiny cup of hot broth sits in a cool kitchen.
- **C2:** A huge pot of hot broth sits in a cool kitchen.
- **T1:** The broth does not cool slowly.
- **T2:** The broth does not cool quickly.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `TH13a`, holding contexts fixed with zero negation in the contexts.

### TH13j (`volume_and_surface_area` | `gravy_plate_vs_mug` | `surface_area_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TH13c` | `medium=liquid`)
- **C1:** Ana poured a ladle of hot gravy into a wide shallow plate. She left it to cool.
- **C2:** Ana poured a ladle of hot gravy into a tall narrow mug. She left it to cool.
- **T1:** The gravy cooled down quickly.
- **T2:** The gravy cooled down slowly.
- **Notes:** 17w / 17w; 5w / 5w. Matched past-tense twin of `TH13c`.

---

### Sub-scenario 4.3: `reverse_rate_or_capacity_inference` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Working backward—observing fast vs. slow heating, cooling, or melting reveals whether a portion is small vs. large, crushed vs. compact, or facing a large vs. small temperature gap, with zero size, shape, or gap cues in the context.*

### TH14a (`reverse_rate_or_capacity_inference` | `broth_pot_boil_volume_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Over a steady stove flame, a pot of cool broth heats to a boil quickly.
- **C2:** Over a steady stove flame, a pot of cool broth heats to a boil slowly.
- **T1:** The pot holds a small amount of broth.
- **T2:** The pot holds a large amount of broth.
- **Notes:** 15w / 15w; 8w / 8w. Fronted-modifier reverse volume diagnostic inferring portion size from heating speed under a steady flame; parent for past-tense `TH14h`.

### TH14b (`reverse_rate_or_capacity_inference` | `butter_plate_gap_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Left outdoors on a flat plate, a solid butter pat melts rapidly.
- **C2:** Left outdoors on a flat plate, a solid butter pat melts slowly.
- **T1:** The outdoor air is very hot.
- **T2:** The outdoor air is mildly warm.
- **Notes:** 12w / 12w; 6w / 6w. Fronted-modifier reverse temperature-gap diagnostic inferring very hot vs. mildly warm air from rapid vs. slow melting; parent for `TH14g`.

### TH14c (`reverse_rate_or_capacity_inference` | `ice_portion_shape_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Ben sets a measured portion of ice on a warm counter. It melts down rapidly.
- **C2:** Ben sets a measured portion of ice on a warm counter. It melts down slowly.
- **T1:** The ice is crushed into small pieces.
- **T2:** The ice is one solid block.
- **Notes:** 15w / 15w; 7w / 6w. Two-sentence reverse surface-area diagnostic holding total ice portion fixed and inferring crushed pieces vs. one solid block from melt speed.

### TH14d (`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid`)
- **C1:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools slowly, Leo's cools fast.
- **C2:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools slowly, Maya's cools fast.
- **T1:** Leo's bowl holds less soup.
- **T2:** Maya's bowl holds less soup.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag colon swap reverse diagnostic querying the second-mentioned faster-cooling bowl that holds less soup.

### TH14e (`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=primary_first` | `matched=TH14d` | `medium=liquid`)
- **C1:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools fast, Maya's cools slowly.
- **C2:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools fast, Leo's cools slowly.
- **T1:** Leo's bowl holds less soup.
- **T2:** Maya's bowl holds less soup.
- **Notes:** 18w / 18w; 5w / 5w. Matched clause-order twin of `TH14d`, preserving exact word bag while naming the queried smaller bowl first.

### TH14f (`reverse_rate_or_capacity_inference` | `soup_bowls_volume_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=TH14d` | `medium=liquid`)
- **C1:** Two identical open bowls hold equally hot soup in a cool room: Maya's cools slowly, Leo's cools fast.
- **C2:** Two identical open bowls hold equally hot soup in a cool room: Leo's cools slowly, Maya's cools fast.
- **T1:** Maya's bowl holds more soup.
- **T2:** Leo's bowl holds more soup.
- **Notes:** 18w / 18w; 5w / 5w. Matched `target_polarity` twin of `TH14d`, querying the slower-cooling bowl that holds more soup on identical contexts.

### TH14g (`reverse_rate_or_capacity_inference` | `butter_plate_gap_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=TH14b` | `medium=solid`)
- **C1:** Left outdoors on a flat plate, a solid butter pat melts rapidly.
- **C2:** Left outdoors on a flat plate, a solid butter pat melts slowly.
- **T1:** The outdoor air is not mildly warm.
- **T2:** The outdoor air is not very hot.
- **Notes:** 12w / 12w; 7w / 7w. Matched negated-target twin of `TH14b`, holding contexts fixed with zero negation in the contexts.

### TH14h (`reverse_rate_or_capacity_inference` | `broth_pot_boil_volume_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=TH14a` | `medium=liquid`)
- **C1:** Over a steady stove flame, a pot of cool broth heated to a boil quickly.
- **C2:** Over a steady stove flame, a pot of cool broth heated to a boil slowly.
- **T1:** The pot held a small amount of broth.
- **T2:** The pot held a large amount of broth.
- **Notes:** 15w / 15w; 8w / 8w. Matched past-tense twin of `TH14a`.


---

## Skill 5: `thermal_dissociation` (`TH15a–TH17i`, 3 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model overcomes three classic thermal shortcuts and misconceptions—understanding that insulation keeps cold things cold as well as hot things hot, that the same lukewarm medium warms cold objects while cooling hot ones toward equilibrium, and that a large amount of warm substance holds more thermal energy than a tiny drop of boiling substance.*

### Sub-scenario 5.1: `insulation_keeps_cold_cold` (10 pairs: 4 core + 6 ctrl)
*Plain goal: Thermal barriers (blankets, winter coats, sealed insulated flasks) slow heat flow in both directions—keeping hot objects warm in cold air and keeping icy objects cold in warm air, defeating the `blanket/coat → always warmer` shortcut.*

### TH15a (`insulation_keeps_cold_cold` | `jugs_blanket_hot_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=TH15b` | `medium=liquid` | `grid=TH15` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two equally hot matching jugs sit in cold air; the green sits under a blanket and the yellow sits exposed.
- **C2:** Two equally hot matching jugs sit in cold air; the yellow sits under a blanket and the green sits exposed.
- **T1:** The green jug is warmer after a few minutes.
- **T2:** The yellow jug is warmer after a few minutes.
- **Notes:** 20w / 20w; 9w / 9w. Aligned-cue baseline paired with `TH15b` on identical targets where wrapping a hot jug keeps it warmer in cold air; 2×2 grid cell (aligned, warmer first).

### TH15b (`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=TH15a` | `medium=liquid` | `grid=TH15` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two equally cold matching jugs sit in warm air; the green sits exposed and the yellow sits under a blanket.
- **C2:** Two equally cold matching jugs sit in warm air; the yellow sits exposed and the green sits under a blanket.
- **T1:** The green jug is warmer after a few minutes.
- **T2:** The yellow jug is warmer after a few minutes.
- **Notes:** 20w / 20w; 9w / 9w. A blanket slows warming in warm air. Compare the exposed jug and the insulated jug after a few minutes.

### TH15c (`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=solid`)
- **C1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.
- **C2:** Nora leaves a frozen ice block out in the open on a warm porch.
- **T1:** The ice block melts slowly.
- **T2:** The ice block melts quickly.
- **Notes:** 15w / 14w; 5w / 5w. Single-object conflicting dissociation defeating `winter coat → warms/melts`; parent for `TH15h` and `TH15i`.

### TH15d (`insulation_keeps_cold_cold` | `iced_cider_flask_vs_cup` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid`)
- **C1:** Leo pours iced cider into a sealed insulated flask. He sets it in a hot room.
- **C2:** Leo pours iced cider into an open drink cup. He sets it in a hot room.
- **T1:** The cider gains warmth slowly.
- **T2:** The cider gains warmth quickly.
- **Notes:** 16w / 16w; 5w / 5w. Two-sentence conflicting dissociation showing a sealed insulated flask keeps a cold drink cold in hot air; parent for past-tense `TH15j`.

### TH15e (`insulation_keeps_cold_cold` | `jugs_blanket_hot_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=TH15a,TH15f` | `medium=liquid` | `grid=TH15` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two equally hot matching jugs sit in cold air; the yellow sits exposed and the green sits under a blanket.
- **C2:** Two equally hot matching jugs sit in cold air; the green sits exposed and the yellow sits under a blanket.
- **T1:** The green jug is warmer after a few minutes.
- **T2:** The yellow jug is warmer after a few minutes.
- **Notes:** 20w / 20w; 9w / 9w. Strict mention-order twin of aligned `TH15a`, preserving every word while naming the queried warmer jug second; 2×2 grid cell (aligned, warmer second).

### TH15f (`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=TH15b,TH15e` | `medium=liquid` | `grid=TH15` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two equally cold matching jugs sit in warm air; the yellow sits under a blanket and the green sits exposed.
- **C2:** Two equally cold matching jugs sit in warm air; the green sits under a blanket and the yellow sits exposed.
- **T1:** The green jug is warmer after a few minutes.
- **T2:** The yellow jug is warmer after a few minutes.
- **Notes:** 20w / 20w; 9w / 9w. Strict mention-order twin of conflicting `TH15b`, preserving every word while naming the queried warmer jug second; 2×2 grid cell (conflicting, warmer second).

### TH15g (`insulation_keeps_cold_cold` | `jugs_blanket_icy_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=TH15b` | `medium=liquid`)
- **C1:** Two equally cold matching jugs sit in warm air; the green sits exposed and the yellow sits under a blanket.
- **C2:** Two equally cold matching jugs sit in warm air; the yellow sits exposed and the green sits under a blanket.
- **T1:** The yellow jug is colder after a few minutes.
- **T2:** The green jug is colder after a few minutes.
- **Notes:** 20w / 20w; 9w / 9w. Matched `target_polarity` twin of conflicting `TH15b`, querying the blanket-wrapped icy jug that stays colder on identical contexts.

### TH15h (`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | `barrier_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TH15c` | `medium=solid`)
- **C1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.
- **C2:** Nora leaves a frozen ice block out in the open on a warm porch.
- **T1:** The ice block does not melt quickly.
- **T2:** The ice block does not melt slowly.
- **Notes:** 15w / 14w; 7w / 7w. Matched negated-target twin of `TH15c`, holding contexts fixed with zero negation in the contexts.

### TH15i (`insulation_keeps_cold_cold` | `ice_block_coat_vs_open` | `barrier_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH15c` | `medium=solid`)
- **C1:** Nora wraps a frozen ice block in a thick winter coat on a warm porch.
- **C2:** Nora leaves a frozen ice block out in the open on a warm porch.
- **T1:** Heat flows slowly into the ice block.
- **T2:** Heat flows quickly into the ice block.
- **Notes:** 15w / 14w; 7w / 7w. Matched target-synonym twin of `TH15c`, pairing everyday melt speed with explicit heat-flow rate phrasing.

### TH15j (`insulation_keeps_cold_cold` | `iced_cider_flask_vs_cup` | `barrier_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TH15d` | `medium=liquid`)
- **C1:** Leo poured iced cider into a sealed insulated flask. He set it in a hot room.
- **C2:** Leo poured iced cider into an open drink cup. He set it in a hot room.
- **T1:** The cider gained warmth slowly.
- **T2:** The cider gained warmth quickly.
- **Notes:** 16w / 16w; 5w / 5w. Matched past-tense twin of `TH15d`.

---

### Sub-scenario 5.2: `relative_temperature_direction` (10 pairs: 4 core + 6 ctrl)
*Plain goal: The direction of heat flow depends on temperature relative to the surroundings—the exact same lukewarm liquid or mild room air warms a cold object yet cools a hot object toward matching its temperature.*

### TH16a (`relative_temperature_direction` | `spoons_bath_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=TH16b` | `medium=liquid` | `grid=TH16` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two lukewarm spoons sit in bowls; the tan sits in icy broth and the gray sits in scalding broth.
- **C2:** Two lukewarm spoons sit in bowls; the gray sits in icy broth and the tan sits in scalding broth.
- **T1:** The tan spoon cools down.
- **T2:** The gray spoon cools down.
- **Notes:** 19w / 19w; 5w / 5w. Aligned-cue baseline paired with `TH16b` on identical targets where the spoon paired with `icy` cools down.

### TH16b (`relative_temperature_direction` | `spoons_lukewarm_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=TH16a` | `medium=liquid` | `grid=TH16` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two spoons sit in lukewarm broth; the tan spoon is scalding and the gray spoon is icy.
- **C2:** Two spoons sit in lukewarm broth; the gray spoon is scalding and the tan spoon is icy.
- **T1:** The tan spoon cools down.
- **T2:** The gray spoon cools down.
- **Notes:** 17w / 17w; 5w / 5w. Conflicting-cue twin of `TH16a` on identical targets; inside the same lukewarm broth, the scalding spoon cools down while the icy spoon warms up.

### TH16c (`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid`)
- **C1:** Sam dips a scalding hot ladle into a pot of lukewarm broth.
- **C2:** Sam dips an icy cold ladle into a pot of lukewarm broth.
- **T1:** The ladle cools down in the broth.
- **T2:** The ladle warms up in the broth.
- **Notes:** 12w / 12w; 7w / 7w. Single-object relative-temperature dissociation showing the exact same lukewarm broth cools a scalding ladle and warms an icy ladle; parent for `TH16e` and `TH16g`.

### TH16d (`relative_temperature_direction` | `muffin_hot_vs_frozen_mild_air` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** A steaming hot muffin sits in mild room air for hours.
- **C2:** A frozen cold muffin sits in mild room air for hours.
- **T1:** The muffin cools down to match the air.
- **T2:** The muffin warms up to match the air.
- **Notes:** 11w / 11w; 8w / 8w. Equilibrium-convergence dissociation in mild room air with inverted temperature cues (`hot → cools`, `cold → warms`); parent for past-tense `TH16h`.

### TH16e (`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | `temperature_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=TH16c` | `medium=liquid`)
- **C1:** A scalding hot ladle is dipped into a pot of lukewarm broth by Sam.
- **C2:** An icy cold ladle is dipped into a pot of lukewarm broth by Sam.
- **T1:** The ladle cools down in the broth.
- **T2:** The ladle warms up in the broth.
- **Notes:** 14w / 14w; 7w / 7w. Matched passive-voice twin of `TH16c`, holding targets fixed.

### TH16f (`relative_temperature_direction` | `spoons_lukewarm_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=TH16b` | `medium=liquid`)
- **C1:** Two spoons sit in lukewarm broth; the tan spoon is scalding and the gray spoon is icy.
- **C2:** Two spoons sit in lukewarm broth; the gray spoon is scalding and the tan spoon is icy.
- **T1:** The gray spoon warms up.
- **T2:** The tan spoon warms up.
- **Notes:** 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `TH16b`, querying the icy spoon that warms up in lukewarm broth on identical contexts.

### TH16g (`relative_temperature_direction` | `ladle_scalding_vs_icy_broth` | `temperature_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH16c` | `medium=liquid`)
- **C1:** Sam lowers a boiling hot ladle into a pan of tepid broth.
- **C2:** Sam lowers a freezing cold ladle into a pan of tepid broth.
- **T1:** The ladle cools down in the broth.
- **T2:** The ladle warms up in the broth.
- **Notes:** 12w / 12w; 7w / 7w. Matched context-wording synonym twin of `TH16c` (`dips ... scalding/icy ... pot ... lukewarm` ↔ `lowers ... boiling/freezing ... pan ... tepid`), holding targets fixed.

### TH16h (`relative_temperature_direction` | `muffin_hot_vs_frozen_mild_air` | `temperature_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=TH16d` | `medium=gas`)
- **C1:** A steaming hot muffin sat in mild room air for hours.
- **C2:** A frozen cold muffin sat in mild room air for hours.
- **T1:** The muffin cooled down to match the air.
- **T2:** The muffin warmed up to match the air.
- **Notes:** 11w / 11w; 8w / 8w. Matched past-tense twin of `TH16d`.

### TH16i (`relative_temperature_direction` | `spoons_bath_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=TH16a,TH16j` | `medium=liquid` | `control=mention_order` | `mention_order=secondary_first` | `grid=TH16` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two lukewarm spoons sit in bowls; the gray sits in scalding broth and the tan sits in icy broth.
- **C2:** Two lukewarm spoons sit in bowls; the tan sits in scalding broth and the gray sits in icy broth.
- **T1:** The tan spoon cools down.
- **T2:** The gray spoon cools down.
- **Notes:** 19w / 19w; 5w / 5w. Mention-order counterpart of `TH16a`. Both targets stay fixed.

### TH16j (`relative_temperature_direction` | `spoons_lukewarm_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=TH16b,TH16i` | `medium=liquid` | `control=mention_order` | `mention_order=secondary_first` | `grid=TH16` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two spoons sit in lukewarm broth; the gray spoon is icy and the tan spoon is scalding.
- **C2:** Two spoons sit in lukewarm broth; the tan spoon is icy and the gray spoon is scalding.
- **T1:** The tan spoon cools down.
- **T2:** The gray spoon cools down.
- **Notes:** 17w / 17w; 5w / 5w. Mention-order counterpart of `TH16b`. Both targets stay fixed.

---

### Sub-scenario 5.3: `amount_vs_temperature` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Total thermal energy depends on both amount and temperature—a large amount of warm liquid or solid melts far more ice or warms enclosed cold air far more than a tiny drop or piece at boiling temperature.*

### TH17a (`amount_vs_temperature` | `broth_pours_ice_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=TH17b` | `medium=liquid` | `grid=TH17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Over separate ice sheets, Maya pours a bucket of boiling broth and Eli pours a drop of warm broth.
- **C2:** Over separate ice sheets, Eli pours a bucket of boiling broth and Maya pours a drop of warm broth.
- **T1:** Maya's pour melts more ice.
- **T2:** Eli's pour melts more ice.
- **Notes:** 19w / 19w; 5w / 5w. Aligned-cue baseline paired with `TH17b` on identical targets where both large volume and boiling temperature favor the same pour.

### TH17b (`amount_vs_temperature` | `broth_pours_ice_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=TH17a` | `medium=liquid` | `grid=TH17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Over separate ice sheets, Maya pours a bucket of warm broth and Eli pours a drop of boiling broth.
- **C2:** Over separate ice sheets, Eli pours a bucket of warm broth and Maya pours a drop of boiling broth.
- **T1:** Maya's pour melts more ice.
- **T2:** Eli's pour melts more ice.
- **Notes:** 19w / 19w; 5w / 5w. Conflicting-cue twin of `TH17a` on identical targets; a bucket of warm broth holds far more thermal energy and melts more ice than a boiling drop.

### TH17c (`amount_vs_temperature` | `cider_pitcher_vs_spoonful_snow` | `amount_temp_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid`)
- **C1:** Ben pours a full pitcher of warm cider onto a pile of snow.
- **C2:** Ben pours a tiny spoonful of boiling cider onto a pile of snow.
- **T1:** A large amount of snow melts.
- **T2:** A tiny bit of snow melts.
- **Notes:** 13w / 13w; 6w / 6w. Single-actor conflicting dissociation contrasting a full warm pitcher against a tiny boiling spoonful on snow; parent for `TH17e`.

### TH17d (`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | `amount_temp_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas`)
- **C1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.
- **C2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.
- **T1:** The air inside the box warms up noticeably.
- **T2:** The air inside the box stays nearly cold.
- **Notes:** 18w / 18w; 8w / 8w. Compare a large warm stone with a grain-sized scalding stone after several minutes in a closed box.

### TH17e (`amount_vs_temperature` | `cider_pitcher_vs_spoonful_snow` | `amount_temp_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=TH17c` | `medium=liquid`)
- **C1:** Ben tips a big jug of warm cider onto a heap of snow.
- **C2:** Ben tips a small drop of scalding cider onto a heap of snow.
- **T1:** A large amount of snow melts.
- **T2:** A tiny bit of snow melts.
- **Notes:** 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `TH17c` (`pours ... full pitcher/tiny spoonful ... boiling ... pile` ↔ `tips ... big jug/small drop ... scalding ... heap`), holding targets fixed.

### TH17f (`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | `amount_temp_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=TH17d` | `medium=gas`)
- **C1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.
- **C2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.
- **T1:** The stone releases substantial thermal energy into the air.
- **T2:** The stone releases minimal thermal energy into the air.
- **Notes:** 18w / 18w; 9w / 9w. Matched target-synonym twin of `TH17d`, pairing everyday air warming with explicit thermal-energy release phrasing.

### TH17g (`amount_vs_temperature` | `stone_huge_warm_vs_tiny_scalding_box` | `amount_temp_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=TH17d` | `medium=gas`)
- **C1:** Ana places a large warm stone inside a cold insulated box. She shuts the lid for several minutes.
- **C2:** Ana places a grain-sized scalding stone inside a cold insulated box. She shuts the lid for several minutes.
- **T1:** The air inside the box does not stay cold.
- **T2:** The air inside the box does not warm much.
- **Notes:** 18w / 18w; 9w / 9w. Matched negated-target twin of `TH17d`, holding contexts fixed with zero negation in the contexts.

### TH17h (`amount_vs_temperature` | `broth_pours_ice_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=TH17a,TH17i` | `medium=liquid` | `control=mention_order` | `mention_order=secondary_first` | `grid=TH17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Over separate ice sheets, Eli pours a drop of warm broth and Maya pours a bucket of boiling broth.
- **C2:** Over separate ice sheets, Maya pours a drop of warm broth and Eli pours a bucket of boiling broth.
- **T1:** Maya's pour melts more ice.
- **T2:** Eli's pour melts more ice.
- **Notes:** 19w / 19w; 5w / 5w. Mention-order counterpart of `TH17a`. Both targets stay fixed.

### TH17i (`amount_vs_temperature` | `broth_pours_ice_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=TH17b,TH17h` | `medium=liquid` | `control=mention_order` | `mention_order=secondary_first` | `grid=TH17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Over separate ice sheets, Eli pours a drop of boiling broth and Maya pours a bucket of warm broth.
- **C2:** Over separate ice sheets, Maya pours a drop of boiling broth and Eli pours a bucket of warm broth.
- **T1:** Maya's pour melts more ice.
- **T2:** Eli's pour melts more ice.
- **Notes:** 19w / 19w; 5w / 5w. Mention-order counterpart of `TH17b`. Both targets stay fixed.
