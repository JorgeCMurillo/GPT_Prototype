# Buoyancy and density family draft — v0.2 (147 pairs: 80 core + 67 matched controls)

Unscored design draft for `buoyancy_and_density`, Family 2 of 6 planned families in the `physical_dynamics_pilot` domain (`gravity_and_slopes`, `buoyancy_and_density`, `fluid_drag_and_lift`, `elasticity_and_restoring_motion`, `rotation_rolling_and_pivots`, `kinematics_and_inertial_frames`).

- **Weighting:** `domain (physical_dynamics) → family (buoyancy_and_density) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Atomic, 1-step qualitative **relative density, floating, sinking, submerged buoyant rise, bulk/hollow density, air buoyancy, relational medium density, upward buoyant support, and floating draft depth** across liquids (`medium=liquid`), gases (`medium=gas`), and air-vs-water contrasts (`medium=mixed`) in five everyday settings (`household_kitchen`, `nature_outdoors`, `marine_boating`, `pool_recreation`, `workshop_utility`).
- **Explicit boundary exclusions:**
  - **No solids as buoyant mediums** → static support lives in `physical_relations_pilot` (`gravity_support`) and solid-vs-fluid passage lives in `physical_interactions_pilot` (`collisions_and_reciprocity`: `solidity_and_passage`).
  - **No obscure density or chemistry trivia** (`oak vs. ebony`, `argon vs. methane`, unstated egg-vs-brine density): relies on **explicit relative density** (`less dense`/`denser`), **grounded physical states** (empty sealed vs. filled, upright hull vs. flooded, inflated vs. squeezed empty, heated vs. cool air), and universal everyday anchors (cork/dry wood/oil/helium vs. stone/iron/honey/regular air).
  - **No falling drag, parachutes, or aerodynamic lift** → deferred to Family 3 (`fluid_drag_and_lift`).
  - **No gravity-on-ramps or pure vertical free fall** → covered in Family 1 (`gravity_and_slopes`).
  - **No compass/cardinal directions (`east`/`west`/`north`/`south`)** → left to `spatial_benchmark`.
- **Scene minimalism & length caps:** Core baselines and `reverse_diagnostic`s use **1 object + 1 fluid medium** (at most 1 actor, no extra props); a 2nd entity is added only for exact word-bag `role_swap__variable_swap` binding controls and Skill 5 `cue_alignment` dissociations. Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas; never call color-differentiated pairs `"identical"`; 1-step; see the separate physical determinacy review.
- **Diagnostic ladder:** Pair plain everyday `lexical_baseline` and `simple_baseline` items with exact word-bag `role_swap__variable_swap` binding controls, `reverse_diagnostic` pairs, `cue_alignment` dissociation grids, and a symmetric 13-control-per-skill linguistic control grid.

In addition to the 65 base controls, Skill 5 includes 2 matched variants for the crossed comparisons. See the domain README for scoring.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `floating_and_sinking_in_liquids` | `relative_density_float_vs_sink`, `submerged_rise_vs_stay_down`, `fluid_and_bubble_layering`, `reverse_liquid_buoyancy_inference` | Drafted | `BD01a–BD04g` | 29 (16 core + 13 ctrl) |
| `hollow_filled_and_trapped_air` | `empty_sealed_vs_filled_containers`, `hull_floating_vs_flooding`, `inflated_vs_deflated_buoyancy`, `reverse_container_state_inference` | Drafted | `BD05a–BD08f` | 29 (16 core + 13 ctrl) |
| `air_buoyancy_and_rising_gases` | `lighter_vs_heavier_than_air_gas`, `heated_air_vs_cool_air_buoyancy`, `untethered_release_in_air`, `reverse_air_buoyancy_inference` | Drafted | `BD09a–BD12g` | 29 (16 core + 13 ctrl) |
| `medium_density_and_buoyant_support` | `denser_vs_less_dense_liquid_medium`, `buoyant_support_and_apparent_weight`, `floating_load_and_draft_depth`, `reverse_medium_or_load_inference` | Drafted | `BD13a–BD16g` | 29 (16 core + 13 ctrl) |
| `buoyancy_and_density_dissociation` | `weight_vs_density`, `size_vs_buoyancy`, `solid_vs_hollow_density`, `falling_in_air_vs_floating_in_water` | Drafted | `BD17a–BD20f` | 31 (16 core + 15 ctrl) |
| **Total** | **20 sub-scenarios** | **Drafted** | **`BD01a–BD20f`** | **147 (80 core + 67 ctrl)** |

## Base linguistic and wording controls (65 pairs; exact symmetric 13-control grid per skill)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.

- **`cue_alignment × mention_order` (2×2 grid on identical targets, `weight_vs_density`):**
  - Aligned, floating block first: `BD17a` | Aligned, floating block second: `BD17e`
  - Conflicting, floating block first: `BD17b` | Conflicting, floating block second: `BD17f`
- **`cue_alignment` (`aligned` ↔ `conflicting` on identical targets):** `BD18a↔BD18b` (`size_vs_buoyancy`)
- **`mention_order` / `clause_order` (10 matched pairs, 2 per skill):** `BD01d↔BD01e`, `BD02d↔BD02e`, `BD05d↔BD05e`, `BD06d↔BD06e`, `BD09d↔BD09e`, `BD10d↔BD10e`, `BD13d↔BD13e`, `BD15d↔BD15e`, `BD17a↔BD17e`, `BD17b↔BD17f`
- **`target_polarity` (`primary` ↔ `converse`, 10 matched pairs, 2 per skill):** `BD03d↔BD03e`, `BD04d↔BD04e`, `BD07d↔BD07e`, `BD08c↔BD08e`, `BD11d↔BD11e`, `BD12c↔BD12e`, `BD14d↔BD14e`, `BD16d↔BD16e`, `BD18b↔BD18e`, `BD19b↔BD19e`
- **`context_voice` (`active` ↔ `passive`, 5 matched pairs, 1 per skill):** `BD01a↔BD01f`, `BD07a↔BD07f`, `BD09a↔BD09f`, `BD15a↔BD15f`, `BD17c↔BD17g`
- **`synonym_predicate` (10 matched pairs, 2 per skill):** `BD01b↔BD01g`, `BD03a↔BD03f`, `BD05a↔BD05f`, `BD06a↔BD06f`, `BD09c↔BD09g`, `BD11c↔BD11f`, `BD13a↔BD13f`, `BD14a↔BD14f`, `BD17d↔BD17h`, `BD19a↔BD19f`
- **`target_synonym` (10 matched pairs, 2 per skill):** `BD02a↔BD02f`, `BD04a↔BD04f`, `BD06b↔BD06g`, `BD08a↔BD08f`, `BD10a↔BD10f`, `BD12a↔BD12f`, `BD13c↔BD13g`, `BD16a↔BD16f`, `BD18c↔BD18f`, `BD20b↔BD20e`
- **`target_form` (`affirmative` ↔ `negated`, 10 matched pairs, 2 per skill):** `BD02b↔BD02g`, `BD03b↔BD03g`, `BD06c↔BD06h`, `BD07b↔BD07g`, `BD09b↔BD09h`, `BD10c↔BD10g`, `BD13b↔BD13h`, `BD15c↔BD15g`, `BD19c↔BD19g`, `BD20a↔BD20f`
- **`tense` (`present` ↔ `past`, 10 matched pairs, 2 per skill):** `BD03c↔BD03h`, `BD04b↔BD04g`, `BD05a↔BD05g`, `BD07c↔BD07h`, `BD11a↔BD11g`, `BD12a↔BD12g`, `BD14b↔BD14g`, `BD16b↔BD16g`, `BD17c↔BD17i`, `BD18d↔BD18g`

---

## Skill 1: `floating_and_sinking_in_liquids` (`BD01a–BD04g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands how relative density governs vertical motion in liquids—objects and fluids less dense than the surrounding liquid float or rise to the top, denser ones sink to the bottom, and observed floating vs. sinking reveals relative density.*

### Sub-scenario 1.1: `relative_density_float_vs_sink` (7 pairs: 4 core + 3 ctrl)
*Plain goal: An object less dense than the surrounding liquid floats at the surface, whereas an object denser than the liquid sinks to the bottom.*

### BD01a (`relative_density_float_vs_sink` | `marker_density_harbor_dock` | `density_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Maya drops a solid marker less dense than water off a harbor dock.
- **C2:** Maya drops a solid marker denser than water off a harbor dock.
- **T1:** The marker floats at the surface.
- **T2:** The marker sinks to the bottom.
- **Notes:** 13w / 12w; 6w / 6w. Explicit relative-density baseline in a harbor setting; parent for `BD01f`.

### BD01b (`relative_density_float_vs_sink` | `wood_vs_iron_block_pond` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Sam tosses a dry pine block into a deep forest pond.
- **C2:** Sam tosses a solid iron block into a deep forest pond.
- **T1:** The block stays afloat overhead.
- **T2:** The block plunges to the mud.
- **Notes:** 11w / 11w; 5w / 6w. Universal everyday nature baseline holding target noun (`The block`) fixed; parent for `BD01g`.

### BD01c (`relative_density_float_vs_sink` | `tile_density_wash_vat` | `density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Placed gently in a water tank, a sample tile is lighter per volume than water.
- **C2:** Placed gently in a water tank, a sample tile is heavier per volume than water.
- **T1:** The tile remains buoyant near the top.
- **T2:** The tile settles all the way down.
- **Notes:** 15w / 15w; 7w / 7w. Expresses relative density without the word `"dense"` (`lighter/heavier per volume`) in a workshop tank scene.

### BD01d (`relative_density_float_vs_sink` | `plugs_density_sink_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Placed in a full sink, the red plug is denser than water and the blue is less dense.
- **C2:** Placed in a full sink, the blue plug is denser than water and the red is less dense.
- **T1:** The blue plug stays floating.
- **T2:** The red plug stays floating.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) querying the second-mentioned buoyant plug; parent for `BD01e`.

### BD01e (`relative_density_float_vs_sink` | `plugs_density_sink_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=BD01d` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Placed in a full sink, the blue plug is less dense than water and the red is denser.
- **C2:** Placed in a full sink, the red plug is less dense than water and the blue is denser.
- **T1:** The blue plug stays floating.
- **T2:** The red plug stays floating.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `BD01d`, preserving every word while naming the buoyant plug first.

### BD01f (`relative_density_float_vs_sink` | `marker_density_harbor_dock` | `density_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=BD01a` | `medium=liquid` | `setting=marine_boating`)
- **C1:** A solid marker less dense than water is dropped off a harbor dock by Maya.
- **C2:** A solid marker denser than water is dropped off a harbor dock by Maya.
- **T1:** The marker floats at the surface.
- **T2:** The marker sinks to the bottom.
- **Notes:** 15w / 14w; 6w / 6w. Matched passive-voice twin of `BD01a`, holding targets fixed.

### BD01g (`relative_density_float_vs_sink` | `wood_vs_iron_block_pond` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD01b` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Sam pitches a dry cedar block into a deep forest pond.
- **C2:** Sam pitches a solid steel block into a deep forest pond.
- **T1:** The block stays afloat overhead.
- **T2:** The block plunges to the mud.
- **Notes:** 11w / 11w; 5w / 6w. Matched context-wording synonym twin of `BD01b` (`tosses ... pine/iron` ↔ `pitches ... cedar/steel`), holding targets fixed.

---

### Sub-scenario 1.2: `submerged_rise_vs_stay_down` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Holding a buoyant object underwater and letting go makes it rise back up to the surface, whereas letting go of a dense object underwater leaves it resting on the floor.*

### BD02a (`submerged_rise_vs_stay_down` | `beach_vs_bowling_ball_pool` | `object_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** At the bottom of a pool, Eli lets go of an inflated beach ball.
- **C2:** At the bottom of a pool, Eli lets go of a solid bowling ball.
- **T1:** The ball rises straight to the surface.
- **T2:** The ball stays put on the floor.
- **Notes:** 14w / 14w; 7w / 7w. Grounded everyday pool contrast keeping target noun (`The ball`) fixed; parent for `BD02f`.

### BD02b (`submerged_rise_vs_stay_down` | `toy_duck_density_tub` | `density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Deep in a filled bathtub, Nora releases a toy duck less dense than water.
- **C2:** Deep in a filled bathtub, Nora releases a toy duck denser than water.
- **T1:** The toy pops up quickly.
- **T2:** The toy stays down below.
- **Notes:** 14w / 13w; 5w / 5w. Explicit relative-density submerged-release scene in a bathtub; parent for `BD02g`.

### BD02c (`submerged_rise_vs_stay_down` | `branch_vs_rock_riverbed` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Pinned to a riverbed, a dry cedar stick breaks loose into the water.
- **C2:** Pinned to a riverbed, a heavy stone slab breaks loose into the water.
- **T1:** It rises upward toward the surface.
- **T2:** It remains down on the riverbed.
- **Notes:** 13w / 13w; 6w / 6w. Non-human nature scene using neutral `"It"` in targets.

### BD02d (`submerged_rise_vs_stay_down` | `buoys_pier_underwater_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Released underwater by a pier, the green buoy is denser than water and the yellow is less dense.
- **C2:** Released underwater by a pier, the yellow buoy is denser than water and the green is less dense.
- **T1:** The yellow buoy shoots upward.
- **T2:** The green buoy shoots upward.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`green` ↔ `yellow`) isolating upward buoyant rise from submerged release; parent for `BD02e`.

### BD02e (`submerged_rise_vs_stay_down` | `buoys_pier_underwater_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=BD02d` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Released underwater by a pier, the yellow buoy is less dense than water and the green is denser.
- **C2:** Released underwater by a pier, the green buoy is less dense than water and the yellow is denser.
- **T1:** The yellow buoy shoots upward.
- **T2:** The green buoy shoots upward.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `BD02d`, preserving every word while naming the rising buoy first.

### BD02f (`submerged_rise_vs_stay_down` | `beach_vs_bowling_ball_pool` | `object_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD02a` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** At the bottom of a pool, Eli lets go of an inflated beach ball.
- **C2:** At the bottom of a pool, Eli lets go of a solid bowling ball.
- **T1:** The ball shoots up to the top.
- **T2:** The ball rests still at the base.
- **Notes:** 14w / 14w; 7w / 7w. Matched target-synonym twin of `BD02a`, holding contexts fixed.

### BD02g (`submerged_rise_vs_stay_down` | `toy_duck_density_tub` | `density_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD02b` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Deep in a filled bathtub, Nora releases a toy duck less dense than water.
- **C2:** Deep in a filled bathtub, Nora releases a toy duck denser than water.
- **T1:** The toy does not stay down below.
- **T2:** The toy does not pop up quickly.
- **Notes:** 14w / 13w; 7w / 7w. Matched negated-target twin of `BD02b`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 1.3: `fluid_and_bubble_layering` (8 pairs: 4 core + 4 ctrl)
*Plain goal: When non-mixing fluids, gas bubbles, or loose grains sit inside a liquid, the less-dense fluid or gas rises to the top layer while the denser fluid or sediment settles to the bottom.*

### BD03a (`fluid_and_bubble_layering` | `oil_vs_honey_water_glass` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Ana pours cooking oil slowly into a tall glass of cold water.
- **C2:** Ana pours thick honey slowly into a tall glass of cold water.
- **T1:** A thin layer forms on top.
- **T2:** A thick pool gathers underneath.
- **Notes:** 12w / 12w; 6w / 5w. Everyday kitchen layering contrast with varied non-pronoun target structure; parent for `BD03f`.

### BD03b (`fluid_and_bubble_layering` | `air_bubbles_vs_sand_pond` | `substance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Halfway down a deep pond, trapped air escapes in tiny bubbles.
- **C2:** Halfway down a deep pond, coarse gravel spills from a torn sack.
- **T1:** It travels upward toward the surface.
- **T2:** It drops downward toward the mud.
- **Notes:** 11w / 12w; 6w / 6w. Nature scene contrasting buoyant rising gas bubbles against dense sinking gravel underwater; parent for `BD03g`.

### BD03c (`fluid_and_bubble_layering` | `diver_bubbles_vs_weights_pool` | `density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Underwater in a calm pool, a swimmer releases tiny air bubbles.
- **C2:** Underwater in a calm pool, a swimmer releases small metal coins.
- **T1:** They drift straight upward to the top.
- **T2:** They sink straight down to the floor.
- **Notes:** 11w / 11w; 7w / 7w. Swimming-pool contrast holding verb (`releases`) fixed between air bubbles and metal coins; parent for past-tense `BD03h`.

### BD03d (`fluid_and_bubble_layering` | `oils_density_vat_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** In a water vat, the white oil is less dense than water and the black oil is denser.
- **C2:** In a water vat, the black oil is less dense than water and the white oil is denser.
- **T1:** The white oil gathers at the top.
- **T2:** The black oil gathers at the top.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`); using `oil` naturally entails immiscibility with water; parent for `BD03e`.

### BD03e (`fluid_and_bubble_layering` | `oils_density_vat_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=BD03d` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** In a water vat, the white oil is less dense than water and the black oil is denser.
- **C2:** In a water vat, the black oil is less dense than water and the white oil is denser.
- **T1:** The black oil settles at the bottom.
- **T2:** The white oil settles at the bottom.
- **Notes:** 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `BD03d`, querying the denser sinking oil on identical contexts.

### BD03f (`fluid_and_bubble_layering` | `oil_vs_honey_water_glass` | `substance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD03a` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Ana streams vegetable oil gently into a tall glass of cold water.
- **C2:** Ana streams dark syrup gently into a tall glass of cold water.
- **T1:** A thin layer forms on top.
- **T2:** A thick pool gathers underneath.
- **Notes:** 12w / 12w; 6w / 5w. Matched context-wording synonym twin of `BD03a` (`pours ... cooking oil/thick honey slowly` ↔ `streams ... vegetable oil/dark syrup gently`), holding targets fixed.

### BD03g (`fluid_and_bubble_layering` | `air_bubbles_vs_sand_pond` | `substance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD03b` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Halfway down a deep pond, trapped air escapes in tiny bubbles.
- **C2:** Halfway down a deep pond, coarse gravel spills from a torn sack.
- **T1:** It does not drop downward toward the mud.
- **T2:** It does not travel upward toward the surface.
- **Notes:** 11w / 12w; 8w / 8w. Matched negated-target twin of `BD03b`, holding contexts fixed with zero negation in contexts.

### BD03h (`fluid_and_bubble_layering` | `diver_bubbles_vs_weights_pool` | `density_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=BD03c` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Underwater in a calm pool, a swimmer released tiny air bubbles.
- **C2:** Underwater in a calm pool, a swimmer released small metal coins.
- **T1:** They drifted straight upward to the top.
- **T2:** They sank straight down to the floor.
- **Notes:** 11w / 11w; 7w / 7w. Matched past-tense twin of `BD03c`.

---

### Sub-scenario 1.4: `reverse_liquid_buoyancy_inference` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—observing whether an object stays at the surface, pops up when released underwater, or settles on the bottom reveals whether it is less dense or denser than the liquid.*

### BD04a (`reverse_liquid_buoyancy_inference` | `cube_lake_float_sink_reverse` | `outcome_swap__density_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Sam places a solid cube in a calm lake. It stays right at the surface.
- **C2:** Sam places a solid cube in a calm lake. It settles down on the lakebed.
- **T1:** The cube is less dense than water.
- **T2:** The cube is denser than water.
- **Notes:** 15w / 15w; 7w / 6w. Reverse diagnostic inferring relative density directly from floating vs. settling on the lakebed; parent for `BD04f`.

### BD04b (`reverse_liquid_buoyancy_inference` | `oil_vat_layer_reverse` | `outcome_swap__density_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Poured into a clear water tank, a sample oil collects along the upper surface.
- **C2:** Poured into a clear water tank, a sample oil settles along the lower floor.
- **T1:** The oil has lower density than water.
- **T2:** The oil has higher density than water.
- **Notes:** 14w / 14w; 7w / 7w. Liquid-layering reverse diagnostic using `lower`/`higher density`; parent for past-tense `BD04g`.

### BD04c (`reverse_liquid_buoyancy_inference` | `balls_pool_rise_sink_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Released underwater in a deep pool, the striped ball pops to the surface and the spotted rests on the floor.
- **C2:** Released underwater in a deep pool, the spotted ball pops to the surface and the striped rests on the floor.
- **T1:** The striped ball is less dense than water.
- **T2:** The spotted ball is less dense than water.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) reverse diagnostic inferring relative density from rising vs. staying down.

### BD04d (`reverse_liquid_buoyancy_inference` | `harbor_markers_float_sink_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Dropped off a boat, the brown marker sinks out of sight while the gray marker bobs on top.
- **C2:** Dropped off a boat, the gray marker sinks out of sight while the brown marker bobs on top.
- **T1:** The brown marker is denser than water.
- **T2:** The gray marker is denser than water.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) reverse diagnostic querying the denser sinking marker; parent for `BD04e`.

### BD04e (`reverse_liquid_buoyancy_inference` | `harbor_markers_float_sink_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=BD04d` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Dropped off a boat, the brown marker sinks out of sight while the gray marker bobs on top.
- **C2:** Dropped off a boat, the gray marker sinks out of sight while the brown marker bobs on top.
- **T1:** The gray marker is less dense than water.
- **T2:** The brown marker is less dense than water.
- **Notes:** 18w / 18w; 8w / 8w. Matched `target_polarity` twin of `BD04d`, querying the floating marker on identical contexts.

### BD04f (`reverse_liquid_buoyancy_inference` | `cube_lake_float_sink_reverse` | `outcome_swap__density_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD04a` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Sam places a solid cube in a calm lake. It stays right at the surface.
- **C2:** Sam places a solid cube in a calm lake. It settles down on the lakebed.
- **T1:** The cube has lower density than water.
- **T2:** The cube has higher density than water.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym twin of `BD04a`, holding contexts fixed.

### BD04g (`reverse_liquid_buoyancy_inference` | `oil_vat_layer_reverse` | `outcome_swap__density_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=BD04b` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Poured into a clear water tank, a sample oil collected along the upper surface.
- **C2:** Poured into a clear water tank, a sample oil settled along the lower floor.
- **T1:** The oil had lower density than water.
- **T2:** The oil had higher density than water.
- **Notes:** 14w / 14w; 7w / 7w. Matched past-tense twin of `BD04b`.

---

## Skill 2: `hollow_filled_and_trapped_air` (`BD05a–BD08f`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model understands how internal contents and trapped air change an object's average density—keeping the outer object the same while sealing air inside vs. filling, flooding, or deflating it flips it between floating and sinking.*

### Sub-scenario 2.1: `empty_sealed_vs_filled_containers` (7 pairs: 4 core + 3 ctrl)
*Plain goal: The exact same sealed container floats on water when empty (trapping air) and sinks when filled with dense material like sand, gravel, or stones.*

### BD05a (`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | `content_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Maya seals an empty glass jar tightly and drops it in a deep tub.
- **C2:** Maya seals a sand-filled glass jar tightly and drops it in a deep tub.
- **T1:** The jar floats on the water.
- **T2:** The jar sinks to the bottom.
- **Notes:** 14w / 14w; 6w / 6w. Same-container baseline contrasting trapped air against dense sand filling; parent for `BD05f` and `BD05g`.

### BD05b (`empty_sealed_vs_filled_containers` | `canteen_air_vs_pebbles_river` | `content_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Eli screws the cap onto an empty metal canteen and drops it in a river.
- **C2:** Eli screws the cap onto a pebble-filled metal canteen and drops it in a river.
- **T1:** The canteen stays buoyant on top.
- **T2:** The canteen plunges down to rock.
- **Notes:** 15w / 15w; 6w / 6w. Outdoor river scene contrasting an air-filled vs. pebble-filled sealed metal canteen.

### BD05c (`empty_sealed_vs_filled_containers` | `jug_empty_vs_stones_pool` | `content_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Tossed into a swimming pool, a tightly capped jug holds only air inside.
- **C2:** Tossed into a swimming pool, a tightly capped jug holds packed wet sand.
- **T1:** The jug stays above water.
- **T2:** The jug drops to the floor.
- **Notes:** 13w / 13w; 5w / 6w. Poolside scene testing trapped air vs. packed wet sand inside a capped jug.

### BD05d (`empty_sealed_vs_filled_containers` | `drums_empty_vs_gravel_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Two sealed steel drums drop into water. The tan drum is empty and the pink drum is full of gravel.
- **C2:** Two sealed steel drums drop into water. The pink drum is empty and the tan drum is full of gravel.
- **T1:** The tan drum stays afloat.
- **T2:** The pink drum stays afloat.
- **Notes:** 20w / 20w; 5w / 5w. A full gravel load contrasts with an empty sealed drum. Parent for `BD05e`.

### BD05e (`empty_sealed_vs_filled_containers` | `drums_empty_vs_gravel_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=BD05d` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Two sealed steel drums drop into water. The pink drum is full of gravel and the tan drum is empty.
- **C2:** Two sealed steel drums drop into water. The tan drum is full of gravel and the pink drum is empty.
- **T1:** The tan drum stays afloat.
- **T2:** The pink drum stays afloat.
- **Notes:** 20w / 20w; 5w / 5w. Mention-order twin of `BD05d`. The empty drum is named second.

### BD05f (`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | `content_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD05a` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Maya closes an empty glass jar tightly and places it in a deep tub.
- **C2:** Maya closes a sand-filled glass jar tightly and places it in a deep tub.
- **T1:** The jar floats on the water.
- **T2:** The jar sinks to the bottom.
- **Notes:** 14w / 14w; 6w / 6w. Matched context-wording synonym twin of `BD05a` (`seals ... drops` ↔ `closes ... places`), holding targets fixed.

### BD05g (`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | `content_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=BD05a` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Maya sealed an empty glass jar tightly and dropped it in a deep tub.
- **C2:** Maya sealed a sand-filled glass jar tightly and dropped it in a deep tub.
- **T1:** The jar floated on the water.
- **T2:** The jar sank to the bottom.
- **Notes:** 14w / 14w; 6w / 6w. Matched past-tense twin of `BD05a`.

---

### Sub-scenario 2.2: `hull_floating_vs_flooding` (8 pairs: 4 core + 4 ctrl)
*Plain goal: An open hollow metal or ceramic vessel set upright on calm water floats while its interior holds air, but sinks once flooded with water.*

### BD06a (`hull_floating_vs_flooding` | `rowboat_dry_vs_flooded_bay` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=marine_boating`)
- **C1:** An open metal rowboat sits dry and upright on a calm deep bay.
- **C2:** An open metal rowboat fills completely with water on a calm deep bay.
- **T1:** The rowboat stays on the surface.
- **T2:** The rowboat drops below the surface.
- **Notes:** 13w / 13w; 6w / 6w. Upright metal hull on calm water avoids foam-core canoe or tipping ambiguities; parent for `BD06f`.

### BD06b (`hull_floating_vs_flooding` | `skiff_bailed_vs_swamped_lake` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Resting upright on a calm lake, a thin iron skiff keeps its hull dry.
- **C2:** Resting upright on a calm lake, a thin iron skiff takes on water until flooded.
- **T1:** The skiff stays afloat.
- **T2:** The skiff sinks under.
- **Notes:** 14w / 15w; 4w / 4w. Lake scene contrasting a dry hull against a flooded hull; parent for `BD06g`.

### BD06c (`hull_floating_vs_flooding` | `tin_pan_dry_vs_water_filled_vat` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Placed upright on a still water tank, an open steel pan holds only air.
- **C2:** Placed upright on a still water tank, an open steel pan is filled to the brim.
- **T1:** The pan rides above the waterline.
- **T2:** The pan drops beneath the waterline.
- **Notes:** 14w / 16w; 6w / 6w. Workshop water-tank scene explicitly specifying upright placement on still water; parent for `BD06h`.

### BD06d (`hull_floating_vs_flooding` | `bowls_dry_vs_flooded_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Upright in a deep sink, the purple steel bowl stays dry inside while the teal fills with water.
- **C2:** Upright in a deep sink, the teal steel bowl stays dry inside while the purple fills with water.
- **T1:** The teal bowl sinks down.
- **T2:** The purple bowl sinks down.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) specifying upright bowls and querying the second-mentioned flooded bowl; parent for `BD06e`.

### BD06e (`hull_floating_vs_flooding` | `bowls_dry_vs_flooded_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=BD06d` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Upright in a deep sink, the teal steel bowl fills with water while the purple stays dry inside.
- **C2:** Upright in a deep sink, the purple steel bowl fills with water while the teal stays dry inside.
- **T1:** The teal bowl sinks down.
- **T2:** The purple bowl sinks down.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `BD06d`, preserving every word while naming the flooded bowl first.

### BD06f (`hull_floating_vs_flooding` | `rowboat_dry_vs_flooded_bay` | `state_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD06a` | `medium=liquid` | `setting=marine_boating`)
- **C1:** An open metal rowboat rests dry and upright on a calm deep bay.
- **C2:** An open metal rowboat floods completely with water on a calm deep bay.
- **T1:** The rowboat stays on the surface.
- **T2:** The rowboat drops below the surface.
- **Notes:** 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `BD06a` (`sits`/`fills` ↔ `rests`/`floods`), holding targets fixed.

### BD06g (`hull_floating_vs_flooding` | `skiff_bailed_vs_swamped_lake` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD06b` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Resting upright on a calm lake, a thin iron skiff keeps its hull dry.
- **C2:** Resting upright on a calm lake, a thin iron skiff takes on water until flooded.
- **T1:** The skiff stays on top.
- **T2:** The skiff goes under water.
- **Notes:** 14w / 15w; 5w / 5w. Matched target-synonym twin of `BD06b`, holding contexts fixed.

### BD06h (`hull_floating_vs_flooding` | `tin_pan_dry_vs_water_filled_vat` | `state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD06c` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Placed upright on a still water tank, an open steel pan holds only air.
- **C2:** Placed upright on a still water tank, an open steel pan is filled to the brim.
- **T1:** The pan does not drop beneath the waterline.
- **T2:** The pan does not ride above the waterline.
- **Notes:** 14w / 16w; 8w / 8w. Matched negated-target twin of `BD06c`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 2.3: `inflated_vs_deflated_buoyancy` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Trapping air inside a rubber float, inner tube, or weighted air pouch makes it stay afloat on water, whereas squeezing or leaking the air out makes it lose buoyancy and sink.*

### BD07a (`inflated_vs_deflated_buoyancy` | `rubber_tube_full_vs_empty_pool` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** The inner tube's rubber is denser than water. Nora drops the fully inflated tube into a pool.
- **C2:** The inner tube's rubber is denser than water. Nora drops the fully deflated tube into a pool.
- **T1:** The tube floats on the surface.
- **T2:** The tube sinks to the bottom.
- **Notes:** 17w / 17w; 6w / 6w. The rubber itself is denser than water. Inflation lowers the overall density. Parent for `BD07f`.

### BD07b (`inflated_vs_deflated_buoyancy` | `dry_bag_inflated_vs_flat_lake` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Carrying a metal lantern inside, a sealed waterproof bag is puffed full of air on a lake.
- **C2:** Carrying a metal lantern inside, a sealed waterproof bag is pressed flat of air on a lake.
- **T1:** The bag remains above water.
- **T2:** The bag disappears under water.
- **Notes:** 17w / 17w; 5w / 5w. Enclosed metal lantern ensures sinking once trapped air is squeezed out; parent for `BD07g`.

### BD07c (`inflated_vs_deflated_buoyancy` | `pouch_air_vs_flat_wash_tub` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Tied around a metal spoon, a sealed plastic pouch is blown full of air in a tub.
- **C2:** Tied around a metal spoon, a sealed plastic pouch is squeezed flat of air in a tub.
- **T1:** The pouch bobs on top.
- **T2:** The pouch drops right down.
- **Notes:** 17w / 17w; 5w / 5w. Kitchen tub scene where the enclosed metal spoon guarantees sinking once air is removed; parent for past-tense `BD07h`.

### BD07d (`inflated_vs_deflated_buoyancy` | `floats_pumped_vs_leaked_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Two rubber floats carry metal anchors; the navy float stays pumped tight and the maroon leaks all its air.
- **C2:** Two rubber floats carry metal anchors; the maroon float stays pumped tight and the navy leaks all its air.
- **T1:** The navy float stays above water.
- **T2:** The maroon float stays above water.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`navy` ↔ `maroon`); attached metal anchors make sinking upon air loss strictly entailed; parent for `BD07e`.

### BD07e (`inflated_vs_deflated_buoyancy` | `floats_pumped_vs_leaked_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=BD07d` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Two rubber floats carry metal anchors; the navy float stays pumped tight and the maroon leaks all its air.
- **C2:** Two rubber floats carry metal anchors; the maroon float stays pumped tight and the navy leaks all its air.
- **T1:** The maroon float sinks below water.
- **T2:** The navy float sinks below water.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD07d`, querying the deflated sinking float on identical contexts.

### BD07f (`inflated_vs_deflated_buoyancy` | `rubber_tube_full_vs_empty_pool` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=BD07a` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** The inner tube's rubber is denser than water. The fully inflated tube is dropped into a pool by Nora.
- **C2:** The inner tube's rubber is denser than water. The fully deflated tube is dropped into a pool by Nora.
- **T1:** The tube floats on the surface.
- **T2:** The tube sinks to the bottom.
- **Notes:** 19w / 19w; 6w / 6w. Passive counterpart of `BD07a` with the same material density and targets.

### BD07g (`inflated_vs_deflated_buoyancy` | `dry_bag_inflated_vs_flat_lake` | `state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD07b` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Carrying a metal lantern inside, a sealed waterproof bag is puffed full of air on a lake.
- **C2:** Carrying a metal lantern inside, a sealed waterproof bag is pressed flat of air on a lake.
- **T1:** The bag does not disappear under water.
- **T2:** The bag does not remain above water.
- **Notes:** 17w / 17w; 7w / 7w. Matched negated-target twin of `BD07b`, holding contexts fixed with zero negation in contexts.

### BD07h (`inflated_vs_deflated_buoyancy` | `pouch_air_vs_flat_wash_tub` | `state_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=BD07c` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Tied around a metal spoon, a sealed plastic pouch was blown full of air in a tub.
- **C2:** Tied around a metal spoon, a sealed plastic pouch was squeezed flat of air in a tub.
- **T1:** The pouch bobbed on top.
- **T2:** The pouch dropped right down.
- **Notes:** 17w / 17w; 5w / 5w. Matched past-tense twin of `BD07c`.

---

### Sub-scenario 2.4: `reverse_container_state_inference` (6 pairs: 4 core + 2 ctrl)
*Plain goal: Working backward—observing whether a sealed container or open metal vessel floats on top or sinks to the bottom reveals whether it traps air or has been filled/flooded.*

### BD08a (`reverse_container_state_inference` | `glass_bottle_pond_contents_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Eli tosses a capped glass bottle into a pond. It bobs high on the water.
- **C2:** Eli tosses a capped glass bottle into a pond. It plunges straight to the mud.
- **T1:** The bottle is empty inside.
- **T2:** The bottle is full inside.
- **Notes:** 15w / 15w; 5w / 5w. Reverse diagnostic inferring air-filled vs. filled interior on a capped glass bottle; parent for `BD08f`.

### BD08b (`reverse_container_state_inference` | `metal_skiff_harbor_flood_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Left tied in a calm harbor, an open steel skiff rides high on the surface.
- **C2:** Left tied in a calm harbor, an open steel skiff disappears down to the harbor floor.
- **T1:** The skiff kept water out.
- **T2:** The skiff flooded with water.
- **Notes:** 15w / 16w; 5w / 5w. Reverse diagnostic inferring dry vs. flooded open steel hull from floating high vs. disappearing underwater.

### BD08c (`reverse_container_state_inference` | `steel_tins_tank_contents_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Set in a deep vat, two sealed steel tins split: the crimson floats on top, the violet sinks down.
- **C2:** Set in a deep vat, two sealed steel tins split: the violet floats on top, the crimson sinks down.
- **T1:** The crimson tin is empty inside.
- **T2:** The violet tin is empty inside.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) reverse diagnostic inferring which sealed steel tin traps air; parent for `BD08e`.

### BD08d (`reverse_container_state_inference` | `tin_boats_pool_flood_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Two open tin boats enter a pool; the dotted stays on top and the plain rests on the floor.
- **C2:** Two open tin boats enter a pool; the plain stays on top and the dotted rests on the floor.
- **T1:** The plain boat filled with water.
- **T2:** The dotted boat filled with water.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap (`dotted` ↔ `plain`) reverse diagnostic inferring which open metal boat flooded.

### BD08e (`reverse_container_state_inference` | `steel_tins_tank_contents_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=BD08c` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Set in a deep vat, two sealed steel tins split: the crimson floats on top, the violet sinks down.
- **C2:** Set in a deep vat, two sealed steel tins split: the violet floats on top, the crimson sinks down.
- **T1:** The violet tin is full inside.
- **T2:** The crimson tin is full inside.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD08c`, querying the filled sinking tin on identical contexts.

### BD08f (`reverse_container_state_inference` | `glass_bottle_pond_contents_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD08a` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Eli tosses a capped glass bottle into a pond. It bobs high on the water.
- **C2:** Eli tosses a capped glass bottle into a pond. It plunges straight to the mud.
- **T1:** The bottle traps only air inside.
- **T2:** The bottle holds dense matter inside.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym twin of `BD08a`, holding contexts fixed.

---

## Skill 3: `air_buoyancy_and_rising_gases` (`BD09a–BD12g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model generalizes buoyancy from liquids to gases (`air`)—balloons, lanterns, or pockets of gas that are less dense or warmer than surrounding air rise upward, denser or cooler ones sink/fall, and observed rising vs. falling reveals the gas's relative density or warmth.*

### Sub-scenario 3.1: `lighter_vs_heavier_than_air_gas` (8 pairs: 4 core + 4 ctrl)
*Plain goal: A balloon filled with gas far less dense than air (or helium) rises upward when released, whereas one filled with ordinary air or gas denser than air sinks downward.*

### BD09a (`lighter_vs_heavier_than_air_gas` | `balloon_gas_density_room` | `density_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=gas` | `setting=household_kitchen`)
- **C1:** In a calm room, Maya releases a balloon filled with gas far less dense than air.
- **C2:** In a calm room, Maya releases a balloon filled with gas far denser than air.
- **T1:** The balloon rises to the ceiling.
- **T2:** The balloon sinks to the floor.
- **Notes:** 16w / 15w; 6w / 6w. Explicit relative-density baseline in air with zero chemistry trivia; parent for `BD09f`.

### BD09b (`lighter_vs_heavier_than_air_gas` | `weather_balloon_gas_workshop` | `density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_utility`)
- **C1:** Inside a tall hall, Ben lets go of a thin bag holding gas much lighter than air.
- **C2:** Inside a tall hall, Ben lets go of a thin bag holding gas much heavier than air.
- **T1:** The bag climbs toward the roof.
- **T2:** The bag settles toward the ground.
- **Notes:** 17w / 17w; 6w / 6w. Uses `much lighter`/`heavier than air` for a thin gas bag inside a tall hall; parent for `BD09h`.

### BD09c (`lighter_vs_heavier_than_air_gas` | `harbor_signal_balloon_gas` | `density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=marine_boating`)
- **C1:** On a calm deck, Ana releases a signal balloon filled with light helium gas.
- **C2:** On a calm deck, Ana releases a signal balloon filled with ordinary breath air.
- **T1:** The balloon drifts up skyward.
- **T2:** The balloon drops down deckward.
- **Notes:** 14w / 14w; 5w / 5w. Familiar everyday `helium` vs. `breath air` contrast on a boat deck; parent for `BD09g`.

### BD09d (`lighter_vs_heavier_than_air_gas` | `balloons_helium_vs_air_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=pool_recreation`)
- **C1:** At a park fair, Sam releases two balloons; the purple holds helium and the teal holds regular air.
- **C2:** At a park fair, Sam releases two balloons; the teal holds helium and the purple holds regular air.
- **T1:** The purple balloon floats skyward.
- **T2:** The teal balloon floats skyward.
- **Notes:** 18w / 18w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) contrasting helium against regular air; parent for `BD09e`.

### BD09e (`lighter_vs_heavier_than_air_gas` | `balloons_helium_vs_air_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=BD09d` | `medium=gas` | `setting=pool_recreation`)
- **C1:** At a park fair, Sam releases two balloons; the teal holds regular air and the purple holds helium.
- **C2:** At a park fair, Sam releases two balloons; the purple holds regular air and the teal holds helium.
- **T1:** The purple balloon floats skyward.
- **T2:** The teal balloon floats skyward.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `BD09d`, preserving every word while naming the rising helium balloon second.

### BD09f (`lighter_vs_heavier_than_air_gas` | `balloon_gas_density_room` | `density_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=BD09a` | `medium=gas` | `setting=household_kitchen`)
- **C1:** In a calm room, a balloon filled with gas far less dense than air is released by Maya.
- **C2:** In a calm room, a balloon filled with gas far denser than air is released by Maya.
- **T1:** The balloon rises to the ceiling.
- **T2:** The balloon sinks to the floor.
- **Notes:** 18w / 17w; 6w / 6w. Matched passive-voice twin of `BD09a`, holding targets fixed.

### BD09g (`lighter_vs_heavier_than_air_gas` | `harbor_signal_balloon_gas` | `density_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD09c` | `medium=gas` | `setting=marine_boating`)
- **C1:** On a calm deck, Ana frees a signal balloon holding light helium gas.
- **C2:** On a calm deck, Ana frees a signal balloon holding ordinary breath air.
- **T1:** The balloon drifts up skyward.
- **T2:** The balloon drops down deckward.
- **Notes:** 13w / 13w; 5w / 5w. Matched context-wording synonym twin of `BD09c` (`releases ... filled with` ↔ `frees ... holding`), holding targets fixed.

### BD09h (`lighter_vs_heavier_than_air_gas` | `weather_balloon_gas_workshop` | `density_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD09b` | `medium=gas` | `setting=workshop_utility`)
- **C1:** Inside a tall hall, Ben lets go of a thin bag holding gas much lighter than air.
- **C2:** Inside a tall hall, Ben lets go of a thin bag holding gas much heavier than air.
- **T1:** The bag does not settle toward the ground.
- **T2:** The bag does not climb toward the roof.
- **Notes:** 17w / 17w; 8w / 8w. Matched negated-target twin of `BD09b`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 3.2: `heated_air_vs_cool_air_buoyancy` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Heating the air inside a balloon or lantern lowers its density relative to surrounding cool air so it rises, whereas letting the air cool makes it descend.*

### BD10a (`heated_air_vs_cool_air_buoyancy` | `hot_air_balloon_burner_field` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** Hovering in cool air, a hot-air balloon's burner blasts strong heat into its canopy.
- **C2:** Hovering in cool air, a hot-air balloon's burner shuts off so its canopy cools.
- **T1:** The balloon climbs higher.
- **T2:** The balloon drops lower.
- **Notes:** 14w / 14w; 4w / 4w. `"Hovering in cool air"` ensures room to climb or drop cleanly; parent for `BD10f`.

### BD10b (`heated_air_vs_cool_air_buoyancy` | `kettle_steam_vs_chilled_mist_kitchen` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=household_kitchen`)
- **C1:** In a chilly kitchen, hot steam puffs out from a boiling kettle spout.
- **C2:** In a chilly kitchen, frigid mist spills out from an open freezer door.
- **T1:** The plume curls up toward the ceiling.
- **T2:** The plume sinks down toward the floor.
- **Notes:** 13w / 13w; 7w / 7w. Everyday kitchen thermal-air-buoyancy contrast using neutral `"The plume"` so temperature cues never echo.

### BD10c (`heated_air_vs_cool_air_buoyancy` | `festival_lantern_flame_vs_out` | `temperature_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=pool_recreation`)
- **C1:** Floating overhead on a cool night, a paper lantern keeps its inner air hot.
- **C2:** Floating overhead on a cool night, a paper lantern loses heat as its air cools.
- **T1:** The lantern rises higher.
- **T2:** The lantern sinks lower.
- **Notes:** 14w / 15w; 4w / 4w. Airborne paper lantern testing warming vs. cooling trapped air; parent for `BD10g`.

### BD10d (`heated_air_vs_cool_air_buoyancy` | `sky_lanterns_hot_vs_cool_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=marine_boating`)
- **C1:** By a cool harbor, two paper lanterns are released; the tan holds hot air and the pink cool air.
- **C2:** By a cool harbor, two paper lanterns are released; the pink holds hot air and the tan cool air.
- **T1:** The tan lantern drifts upward.
- **T2:** The pink lantern drifts upward.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (`tan` ↔ `pink`) testing thermal air buoyancy over a cool harbor; parent for `BD10e`.

### BD10e (`heated_air_vs_cool_air_buoyancy` | `sky_lanterns_hot_vs_cool_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=BD10d` | `medium=gas` | `setting=marine_boating`)
- **C1:** By a cool harbor, two paper lanterns are released; the pink holds cool air and the tan hot air.
- **C2:** By a cool harbor, two paper lanterns are released; the tan holds cool air and the pink hot air.
- **T1:** The tan lantern drifts upward.
- **T2:** The pink lantern drifts upward.
- **Notes:** 19w / 19w; 5w / 5w. Strict mention-order twin of `BD10d`, preserving every word while naming the rising hot-air lantern second.

### BD10f (`heated_air_vs_cool_air_buoyancy` | `hot_air_balloon_burner_field` | `temperature_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD10a` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** Hovering in cool air, a hot-air balloon's burner blasts strong heat into its canopy.
- **C2:** Hovering in cool air, a hot-air balloon's burner shuts off so its canopy cools.
- **T1:** The balloon rises upward.
- **T2:** The balloon descends downward.
- **Notes:** 14w / 14w; 4w / 4w. Matched target-synonym twin of `BD10a`, holding contexts fixed.

### BD10g (`heated_air_vs_cool_air_buoyancy` | `festival_lantern_flame_vs_out` | `temperature_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD10c` | `medium=gas` | `setting=pool_recreation`)
- **C1:** Floating overhead on a cool night, a paper lantern keeps its inner air hot.
- **C2:** Floating overhead on a cool night, a paper lantern loses heat as its air cools.
- **T1:** The lantern does not sink lower.
- **T2:** The lantern does not rise higher.
- **Notes:** 14w / 15w; 6w / 6w. Matched negated-target twin of `BD10c`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 3.3: `untethered_release_in_air` (7 pairs: 4 core + 3 ctrl)
*Plain goal: When a tether snaps on a balloon held above the ground, a lighter-than-air balloon shoots upward while a regular-air or water-filled balloon plunges downward.*

### BD11a (`untethered_release_in_air` | `dock_post_balloon_snap` | `content_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=marine_boating`)
- **C1:** Tied high on a dock post, a helium balloon snaps free.
- **C2:** Tied high on a dock post, a water-filled balloon snaps free.
- **T1:** The balloon shoots into the sky.
- **T2:** The balloon plunges to the dock.
- **Notes:** 11w / 11w; 6w / 6w. Neutral tether framing gives room to rise or fall without hinting direction; parent for past-tense `BD11g`.

### BD11b (`untethered_release_in_air` | `rafter_balloon_unclipped_workshop` | `density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_utility`)
- **C1:** Clipped mid-wall in a high shed, a balloon holding gas less dense than air slips loose.
- **C2:** Clipped mid-wall in a high shed, a balloon holding gas denser than air slips loose.
- **T1:** It drifts straight up to the roof.
- **T2:** It falls straight down to the floor.
- **Notes:** 16w / 15w; 7w / 7w. Explicit relative-density release from mid-wall height in a workshop shed.

### BD11c (`untethered_release_in_air` | `fence_balloon_untied_park` | `content_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** Leo unties a balloon full of lighter-than-air gas from a tall park post.
- **C2:** Leo unties a balloon full of plain breath air from a tall park post.
- **T1:** The balloon rises away overhead.
- **T2:** The balloon tumbles toward grass.
- **Notes:** 13w / 14w; 5w / 5w. Outdoor park release contrasting lighter-than-air gas against plain breath air; parent for `BD11f`.

### BD11d (`untethered_release_in_air` | `hook_balloons_snap_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=gas` | `setting=household_kitchen`)
- **C1:** Tied to a high hook, two balloons snap loose; the striped holds lighter-than-air gas and the spotted regular air.
- **C2:** Tied to a high hook, two balloons snap loose; the spotted holds lighter-than-air gas and the striped regular air.
- **T1:** The spotted balloon drops downward.
- **T2:** The striped balloon drops downward.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (`striped` ↔ `spotted`) querying the second-mentioned sinking balloon; parent for `BD11e`.

### BD11e (`untethered_release_in_air` | `hook_balloons_snap_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=BD11d` | `medium=gas` | `setting=household_kitchen`)
- **C1:** Tied to a high hook, two balloons snap loose; the striped holds lighter-than-air gas and the spotted regular air.
- **C2:** Tied to a high hook, two balloons snap loose; the spotted holds lighter-than-air gas and the striped regular air.
- **T1:** The striped balloon floats upward.
- **T2:** The spotted balloon floats upward.
- **Notes:** 19w / 19w; 5w / 5w. Matched `target_polarity` twin of `BD11d`, querying the rising balloon on identical contexts.

### BD11f (`untethered_release_in_air` | `fence_balloon_untied_park` | `content_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD11c` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** Leo unfastens a balloon packed with lighter-than-air gas from a tall park post.
- **C2:** Leo unfastens a balloon packed with plain breath air from a tall park post.
- **T1:** The balloon rises away overhead.
- **T2:** The balloon tumbles toward grass.
- **Notes:** 13w / 14w; 5w / 5w. Matched context-wording synonym twin of `BD11c` (`unties ... full of` ↔ `unfastens ... packed with`), holding targets fixed.

### BD11g (`untethered_release_in_air` | `dock_post_balloon_snap` | `content_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=BD11a` | `medium=gas` | `setting=marine_boating`)
- **C1:** Tied high on a dock post, a helium balloon snapped free.
- **C2:** Tied high on a dock post, a water-filled balloon snapped free.
- **T1:** The balloon shot into the sky.
- **T2:** The balloon plunged to the dock.
- **Notes:** 11w / 11w; 6w / 6w. Matched past-tense twin of `BD11a`.

---

### Sub-scenario 3.4: `reverse_air_buoyancy_inference` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—observing whether a released balloon or lantern rises toward the ceiling/sky or sinks toward the floor/ground reveals whether the gas inside is less dense or warmer than surrounding air.*

### BD12a (`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | `outcome_swap__density_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=workshop_utility`)
- **C1:** In a still workshop, Eli releases a sealed balloon. It rises straight to the rafters.
- **C2:** In a still workshop, Eli releases a sealed balloon. It sinks straight to the floor.
- **T1:** The balloon as a whole is less dense than air.
- **T2:** The balloon as a whole is denser than air.
- **Notes:** 15w / 15w; 10w / 9w. Infer the overall density of the sealed balloon, including its contents and skin.

### BD12b (`reverse_air_buoyancy_inference` | `hot_air_balloon_climb_drop_reverse` | `outcome_swap__temperature_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=gas` | `setting=pool_recreation`)
- **C1:** Airborne above a cool field, a hot-air balloon begins climbing steadily skyward.
- **C2:** Airborne above a cool field, a hot-air balloon begins sinking steadily groundward.
- **T1:** The air inside its canopy grew warmer.
- **T2:** The air inside its canopy grew cooler.
- **Notes:** 12w / 12w; 7w / 7w. Reverse thermal-buoyancy diagnostic inferring canopy warming vs. cooling from climbing vs. sinking.

### BD12c (`reverse_air_buoyancy_inference` | `lanterns_warm_air_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** Released in cool night air, the crimson paper lantern rises skyward and the violet drops to the grass.
- **C2:** Released in cool night air, the violet paper lantern rises skyward and the crimson drops to the grass.
- **T1:** The crimson lantern holds warmer air.
- **T2:** The violet lantern holds warmer air.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) reverse diagnostic inferring warmer trapped air; parent for `BD12e`.

### BD12d (`reverse_air_buoyancy_inference` | `kitchen_balloons_density_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=gas` | `setting=household_kitchen`)
- **C1:** Let go indoors, the brown balloon hugs the ceiling while the gray balloon rests on the tiles.
- **C2:** Let go indoors, the gray balloon hugs the ceiling while the brown balloon rests on the tiles.
- **T1:** The gray balloon is denser overall.
- **T2:** The brown balloon is denser overall.
- **Notes:** 17w / 17w; 6w / 6w. The comparison concerns each balloon as a whole.

### BD12e (`reverse_air_buoyancy_inference` | `lanterns_warm_air_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=BD12c` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** Released in cool night air, the crimson paper lantern rises skyward and the violet drops to the grass.
- **C2:** Released in cool night air, the violet paper lantern rises skyward and the crimson drops to the grass.
- **T1:** The violet lantern holds cooler air.
- **T2:** The crimson lantern holds cooler air.
- **Notes:** 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `BD12c`, querying the sinking cooler-air lantern on identical contexts.

### BD12f (`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | `outcome_swap__density_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD12a` | `medium=gas` | `setting=workshop_utility`)
- **C1:** In a still workshop, Eli releases a sealed balloon. It rises straight to the rafters.
- **C2:** In a still workshop, Eli releases a sealed balloon. It sinks straight to the floor.
- **T1:** The entire balloon weighs less than an equal volume of air.
- **T2:** The entire balloon weighs more than an equal volume of air.
- **Notes:** 15w / 15w; 11w / 11w. Matched target-synonym twin of `BD12a`, holding contexts fixed.

### BD12g (`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | `outcome_swap__density_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=BD12a` | `medium=gas` | `setting=workshop_utility`)
- **C1:** In a still workshop, Eli released a sealed balloon. It rose straight to the rafters.
- **C2:** In a still workshop, Eli released a sealed balloon. It sank straight to the floor.
- **T1:** The balloon as a whole was less dense than air.
- **T2:** The balloon as a whole was denser than air.
- **Notes:** 15w / 15w; 10w / 9w. Infer the overall density of the sealed balloon, including its contents and skin.

---

## Skill 4: `medium_density_and_buoyant_support` (`BD13a–BD16g`, 4 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model treats buoyancy as a relational upward fluid force—a denser surrounding liquid lets the same object float instead of sinking, water pushes upward to reduce the apparent weight of submerged objects, adding cargo makes a floating vessel sit deeper, and observed floating or draft depth reveals liquid density or cargo load.*

### Sub-scenario 4.1: `denser_vs_less_dense_liquid_medium` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Because buoyancy depends on relative density, the exact same object floats in a liquid denser than itself and sinks in a liquid less dense than itself.*

### BD13a (`denser_vs_less_dense_liquid_medium` | `bead_liquid_density_glass` | `medium_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Maya drops a small bead into a liquid denser than the bead.
- **C2:** Maya drops a small bead into a liquid less dense than the bead.
- **T1:** The bead floats near the top.
- **T2:** The bead sinks to the bottom.
- **Notes:** 12w / 13w; 6w / 6w. Explicit relational-medium baseline requiring zero material trivia; parent for `BD13f`.

### BD13b (`denser_vs_less_dense_liquid_medium` | `swimmer_salty_sea_vs_fresh_river` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** A swimmer lies back in very salty dense sea water.
- **C2:** A swimmer lies back in plain fresh river water.
- **T1:** The swimmer floats higher in the water.
- **T2:** The swimmer sits lower in the water.
- **Notes:** 10w / 9w; 7w / 7w. Universal saltwater-vs-freshwater buoyancy scene grounded explicitly with `"dense"`; parent for `BD13h`.

### BD13c (`denser_vs_less_dense_liquid_medium` | `ship_salty_sea_vs_fresh_river` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=marine_boating`)
- **C1:** A loaded freighter sails from a fresh river into denser salt sea water.
- **C2:** A loaded freighter sails from denser salt sea water into a fresh river.
- **T1:** The ship now rides slightly higher.
- **T2:** The ship now rides slightly lower.
- **Notes:** 13w / 13w; 6w / 6w. Before→after harbor/river transition using `"now"` so `"higher"`/`"lower"` is non-dangling; parent for `BD13g`.

### BD13d (`denser_vs_less_dense_liquid_medium` | `beads_liquid_density_vat_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Matching beads enter two vats; the navy liquid is denser than a bead and the maroon is less dense.
- **C2:** Matching beads enter two vats; the maroon liquid is denser than a bead and the navy is less dense.
- **T1:** The bead floats in the navy liquid.
- **T2:** The bead floats in the maroon liquid.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`navy` ↔ `maroon`) stating liquid density relative to the bead; parent for `BD13e`.

### BD13e (`denser_vs_less_dense_liquid_medium` | `beads_liquid_density_vat_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=BD13d` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Matching beads enter two vats; the maroon liquid is less dense than a bead and the navy is denser.
- **C2:** Matching beads enter two vats; the navy liquid is less dense than a bead and the maroon is denser.
- **T1:** The bead floats in the navy liquid.
- **T2:** The bead floats in the maroon liquid.
- **Notes:** 19w / 19w; 7w / 7w. Strict mention-order twin of `BD13d`, preserving every word while naming the denser floating-bead liquid second.

### BD13f (`denser_vs_less_dense_liquid_medium` | `bead_liquid_density_glass` | `medium_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD13a` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Maya places a small bead in a fluid denser than the bead.
- **C2:** Maya places a small bead in a fluid less dense than the bead.
- **T1:** The bead floats near the top.
- **T2:** The bead sinks to the bottom.
- **Notes:** 12w / 13w; 6w / 6w. Matched context-wording synonym twin of `BD13a` (`drops ... into a liquid` ↔ `places ... in a fluid`), holding targets fixed.

### BD13g (`denser_vs_less_dense_liquid_medium` | `ship_salty_sea_vs_fresh_river` | `medium_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD13c` | `medium=liquid` | `setting=marine_boating`)
- **C1:** A loaded freighter sails from a fresh river into denser salt sea water.
- **C2:** A loaded freighter sails from denser salt sea water into a fresh river.
- **T1:** The hull now sits higher in water.
- **T2:** The hull now sits lower in water.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym twin of `BD13c`, holding contexts fixed.

### BD13h (`denser_vs_less_dense_liquid_medium` | `swimmer_salty_sea_vs_fresh_river` | `medium_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD13b` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** A swimmer lies back in very salty dense sea water.
- **C2:** A swimmer lies back in plain fresh river water.
- **T1:** The swimmer does not sit lower in the water.
- **T2:** The swimmer does not float higher in the water.
- **Notes:** 10w / 9w; 9w / 9w. Matched negated-target twin of `BD13b`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 4.2: `buoyant_support_and_apparent_weight` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Even on dense objects that sink, surrounding water pushes upward and supports part of their weight—making a submerged object feel lighter when lowered into water and heavier when lifted into air.*

### BD14a (`buoyant_support_and_apparent_weight` | `rock_lowered_vs_lifted_lake` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=nature_outdoors`)
- **C1:** Wading in a lake, Eli lowers a heavy rock from the air beneath the water.
- **C2:** Wading in a lake, Eli lifts a heavy rock from beneath the water into the air.
- **T1:** The rock suddenly feels lighter.
- **T2:** The rock suddenly feels heavier.
- **Notes:** 15w / 16w; 5w / 5w. Before→after cross-medium transition makes `"lighter"`/`"heavier"` physically exact even for a heavy rock; parent for `BD14f`.

### BD14b (`buoyant_support_and_apparent_weight` | `anchor_raised_from_harbor` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=marine_boating`)
- **C1:** Hauling a heavy iron anchor, Leo pulls it out of the harbor into open air.
- **C2:** Lowering a heavy iron anchor, Leo dips it from open air down into the harbor.
- **T1:** The rope now feels a stronger tug.
- **T2:** The rope now feels a weaker tug.
- **Notes:** 15w / 15w; 7w / 7w. Marine anchor cross-medium scene using `"now"`; parent for past-tense `BD14g`.

### BD14c (`buoyant_support_and_apparent_weight` | `pot_dipped_vs_lifted_sink` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=mixed` | `setting=household_kitchen`)
- **C1:** The sealed metal pot would sink if released. Sam lowers it fully underwater and holds it still.
- **C2:** The sealed metal pot would sink if released. Sam lifts it clear of the water and holds it still.
- **T1:** Holding the pot now takes less strain.
- **T2:** Holding the pot now takes more strain.
- **Notes:** 17w / 19w; 7w / 7w. Compare stationary support after immersion and removal. The sealed pot has negative buoyancy.

### BD14d (`buoyant_support_and_apparent_weight` | `diving_bricks_pool_vs_air_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=mixed` | `setting=pool_recreation`)
- **C1:** Nora keeps a dotted brick underwater and raises an equally weighted plain brick into the air.
- **C2:** Nora keeps a plain brick underwater and raises an equally weighted dotted brick into the air.
- **T1:** The dotted brick feels lighter to hold.
- **T2:** The plain brick feels lighter to hold.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) with natural inline equivalence phrasing; parent for `BD14e`.

### BD14e (`buoyant_support_and_apparent_weight` | `diving_bricks_pool_vs_air_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=BD14d` | `medium=mixed` | `setting=pool_recreation`)
- **C1:** Nora keeps a dotted brick underwater and raises an equally weighted plain brick into the air.
- **C2:** Nora keeps a plain brick underwater and raises an equally weighted dotted brick into the air.
- **T1:** The plain brick feels heavier to hold.
- **T2:** The dotted brick feels heavier to hold.
- **Notes:** 16w / 16w; 7w / 7w. Matched `target_polarity` twin of `BD14d`, querying the air-held heavier brick on identical contexts.

### BD14f (`buoyant_support_and_apparent_weight` | `rock_lowered_vs_lifted_lake` | `medium_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=BD14a` | `medium=mixed` | `setting=nature_outdoors`)
- **C1:** Wading in a lake, Eli dips a heavy rock from the air under the water.
- **C2:** Wading in a lake, Eli raises a heavy rock from under the water into the air.
- **T1:** The rock suddenly feels lighter.
- **T2:** The rock suddenly feels heavier.
- **Notes:** 15w / 16w; 5w / 5w. Matched context-wording synonym twin of `BD14a` (`lowers`/`lifts ... beneath` ↔ `dips`/`raises ... under`), holding targets fixed.

### BD14g (`buoyant_support_and_apparent_weight` | `anchor_raised_from_harbor` | `medium_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=BD14b` | `medium=mixed` | `setting=marine_boating`)
- **C1:** Hauling a heavy iron anchor, Leo pulled it out of the harbor into open air.
- **C2:** Lowering a heavy iron anchor, Leo dipped it from open air down into the harbor.
- **T1:** The rope then felt a stronger tug.
- **T2:** The rope then felt a weaker tug.
- **Notes:** 15w / 15w; 7w / 7w. Matched past-tense twin of `BD14b`.

---

### Sub-scenario 4.3: `floating_load_and_draft_depth` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Adding weight to a floating boat or raft pushes it deeper into the water to displace more water, whereas unloading it lets it ride higher.*

### BD15a (`floating_load_and_draft_depth` | `barge_stack_vs_unload_harbor` | `load_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Dock workers stack heavy steel crates onto a floating cargo barge.
- **C2:** Dock workers unload heavy steel crates off a floating cargo barge.
- **T1:** The barge now sits deeper in the water.
- **T2:** The barge now rides higher in the water.
- **Notes:** 11w / 11w; 8w / 8w. Harbor cargo-barge baseline with `"now"` making the draft-depth shift explicit; parent for `BD15f`.

### BD15b (`floating_load_and_draft_depth` | `canoe_campers_board_vs_step_out` | `load_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Two campers step into a floating canoe beside a quiet riverbank.
- **C2:** Two campers step out of a floating canoe onto a quiet riverbank.
- **T1:** The canoe settles lower now.
- **T2:** The canoe rises higher now.
- **Notes:** 11w / 12w; 5w / 5w. Outdoor canoe loading/unloading scene with crisp trailing `"now"`.

### BD15c (`floating_load_and_draft_depth` | `tray_weights_added_vs_removed_tub` | `load_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Ana sets heavy brass nuts onto a wide tray floating in a wash tank.
- **C2:** Ana lifts heavy brass nuts off a wide tray floating in a wash tank.
- **T1:** The tray now sinks lower in the tank.
- **T2:** The tray now floats higher in the tank.
- **Notes:** 14w / 14w; 8w / 8w. Workshop wash-tank scene contrasting adding vs. removing load; parent for `BD15g`.

### BD15d (`floating_load_and_draft_depth` | `rafts_gear_vs_empty_pool_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** On a calm pool, two matching rafts float; the striped carries heavy gear and the spotted sits empty.
- **C2:** On a calm pool, two matching rafts float; the spotted carries heavy gear and the striped sits empty.
- **T1:** The striped raft sits deeper in water.
- **T2:** The spotted raft sits deeper in water.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) on matching pool rafts; parent for `BD15e`.

### BD15e (`floating_load_and_draft_depth` | `rafts_gear_vs_empty_pool_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=BD15d` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** On a calm pool, two matching rafts float; the spotted sits empty and the striped carries heavy gear.
- **C2:** On a calm pool, two matching rafts float; the striped sits empty and the spotted carries heavy gear.
- **T1:** The striped raft sits deeper in water.
- **T2:** The spotted raft sits deeper in water.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `BD15d`, preserving every word while naming the loaded deeper raft second.

### BD15f (`floating_load_and_draft_depth` | `barge_stack_vs_unload_harbor` | `load_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=BD15a` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Heavy steel crates are stacked onto a floating cargo barge by dock workers.
- **C2:** Heavy steel crates are unloaded off a floating cargo barge by dock workers.
- **T1:** The barge now sits deeper in the water.
- **T2:** The barge now rides higher in the water.
- **Notes:** 13w / 13w; 8w / 8w. Matched passive-voice twin of `BD15a`, holding targets fixed.

### BD15g (`floating_load_and_draft_depth` | `tray_weights_added_vs_removed_tub` | `load_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=BD15c` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Ana sets heavy brass nuts onto a wide tray floating in a wash tank.
- **C2:** Ana lifts heavy brass nuts off a wide tray floating in a wash tank.
- **T1:** The tray does not float higher in the tank.
- **T2:** The tray does not sink lower in the tank.
- **Notes:** 14w / 14w; 9w / 9w. Matched negated-target twin of `BD15c`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 4.4: `reverse_medium_or_load_inference` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—observing a floating boat riding deep vs. high reveals a heavy vs. light cargo load, and observing the same object floating in one liquid and sinking in another reveals which liquid is denser.*

### BD16a (`reverse_medium_or_load_inference` | `barge_draft_load_reverse` | `outcome_swap__load_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Docked in a calm harbor, a flat cargo barge rides very deep in the water.
- **C2:** Docked in a calm harbor, a flat cargo barge rides very high on the water.
- **T1:** The barge carries a heavy load.
- **T2:** The barge carries a light load.
- **Notes:** 15w / 15w; 6w / 6w. Reverse diagnostic inferring cargo load from floating draft depth; parent for `BD16f`.

### BD16b (`reverse_medium_or_load_inference` | `toy_boat_pool_load_reverse` | `outcome_swap__load_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Floating on a pool, Maya's toy raft sits almost up to its rim in water.
- **C2:** Floating on a pool, Maya's toy raft rides high with most of its hull dry.
- **T1:** The raft is heavily loaded.
- **T2:** The raft is lightly loaded.
- **Notes:** 15w / 15w; 5w / 5w. Poolside reverse diagnostic inferring load from draft height; parent for past-tense `BD16g`.

### BD16c (`reverse_medium_or_load_inference` | `bead_two_jars_density_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Tested in two clear jars, the same bead floats in the tan jar and sinks in the pink jar.
- **C2:** Tested in two clear jars, the same bead floats in the pink jar and sinks in the tan jar.
- **T1:** The tan jar holds a denser liquid.
- **T2:** The pink jar holds a denser liquid.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) reverse diagnostic inferring which jar contains the denser liquid without food trivia.

### BD16d (`reverse_medium_or_load_inference` | `block_two_vats_density_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Placed in separate vats, the same rubber plug sinks in the purple liquid and floats in the teal liquid.
- **C2:** Placed in separate vats, the same rubber plug sinks in the teal liquid and floats in the purple liquid.
- **T1:** The teal liquid is denser.
- **T2:** The purple liquid is denser.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) querying the second-mentioned denser vat; parent for `BD16e`.

### BD16e (`reverse_medium_or_load_inference` | `block_two_vats_density_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=BD16d` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Placed in separate vats, the same rubber plug sinks in the purple liquid and floats in the teal liquid.
- **C2:** Placed in separate vats, the same rubber plug sinks in the teal liquid and floats in the purple liquid.
- **T1:** The purple liquid is less dense.
- **T2:** The teal liquid is less dense.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD16d`, querying the less-dense liquid on identical contexts.

### BD16f (`reverse_medium_or_load_inference` | `barge_draft_load_reverse` | `outcome_swap__load_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=BD16a` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Docked in a calm harbor, a flat cargo barge rides very deep in the water.
- **C2:** Docked in a calm harbor, a flat cargo barge rides very high on the water.
- **T1:** Heavy cargo weighs the barge down.
- **T2:** Little cargo weighs the barge down.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym twin of `BD16a`, holding contexts fixed.

### BD16g (`reverse_medium_or_load_inference` | `toy_boat_pool_load_reverse` | `outcome_swap__load_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=BD16b` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Floating on a pool, Maya's toy raft sat almost up to its rim in water.
- **C2:** Floating on a pool, Maya's toy raft rode high with most of its hull dry.
- **T1:** The raft was heavily loaded.
- **T2:** The raft was lightly loaded.
- **Notes:** 15w / 15w; 5w / 5w. Matched past-tense twin of `BD16b`.

---

## Skill 5: `buoyancy_and_density_dissociation` (`BD17a–BD20f`, 4 sub-scenarios, 31 pairs)

*Plain definition: Tests whether the model relies on relative bulk density rather than competing surface heuristics (`heavy → sinks`, `huge → sinks`, `dense material → always sinks`, `falls in air → sinks in water`), using matched `aligned` vs. `conflicting` cue pairs and density-grounded dissociations across liquids and gases.*

### Sub-scenario 5.1: `weight_vs_density` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Relative density—not total weight—determines whether an object floats or sinks in water, so a heavy less-dense object floats while a light denser object sinks.*

### BD17a (`weight_vs_density` | `blocks_weight_density_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=BD17b` | `medium=liquid` | `setting=marine_boating` | `grid=BD17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** In a harbor, two blocks drop: the light red is less dense than water, the heavy blue denser.
- **C2:** In a harbor, two blocks drop: the light blue is less dense than water, the heavy red denser.
- **T1:** The red block floats on top.
- **T2:** The blue block floats on top.
- **Notes:** 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `BD17b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `BD17b`, `BD17e`, `BD17f`.

### BD17b (`weight_vs_density` | `blocks_weight_density_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=BD17a` | `medium=liquid` | `setting=marine_boating` | `grid=BD17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** In a harbor, two blocks drop: the heavy red is less dense than water, the light blue denser.
- **C2:** In a harbor, two blocks drop: the heavy blue is less dense than water, the light red denser.
- **T1:** The red block floats on top.
- **T2:** The blue block floats on top.
- **Notes:** 18w / 18w; 6w / 6w. Conflicting-cue twin of `BD17a` on identical targets; defeats a `heavy → sinks, light → floats` heuristic.

### BD17c (`weight_vs_density` | `heavy_vs_light_object_lake` | `weight_density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Into a calm lake, Sam places a heavy solid object less dense than water.
- **C2:** Into a calm lake, Sam places a light solid object denser than water.
- **T1:** The object stays afloat.
- **T2:** The object sinks down.
- **Notes:** 14w / 13w; 4w / 4w. Single-object density-grounded conflicting baseline holding the placement verb (`places`) fixed; parent for `BD17g` and `BD17i`.

### BD17d (`weight_vs_density` | `heavy_jug_vs_light_coin_tub` | `weight_density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** In a full bathtub, Maya releases a heavy sealed empty jug on the water.
- **C2:** In a full bathtub, Maya releases a light tiny metal coin on the water.
- **T1:** It bobs happily on top.
- **T2:** It plunges straight down below.
- **Notes:** 14w / 14w; 5w / 5w. Everyday household conflicting dissociation holding the verb (`releases`) fixed across both contexts; parent for `BD17h`.

### BD17e (`weight_vs_density` | `blocks_weight_density_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=aligned` | `mention_order=secondary_first` | `matched=BD17a,BD17f` | `medium=liquid` | `setting=marine_boating` | `grid=BD17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** In a harbor, two blocks drop: the heavy blue is denser than water, the light red less dense.
- **C2:** In a harbor, two blocks drop: the heavy red is denser than water, the light blue less dense.
- **T1:** The red block floats on top.
- **T2:** The blue block floats on top.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `BD17a` (aligned, floating block second); completes 2×2 grid with `BD17a`, `BD17b`, `BD17f`.

### BD17f (`weight_vs_density` | `blocks_weight_density_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=conflicting` | `mention_order=secondary_first` | `matched=BD17b,BD17e` | `medium=liquid` | `setting=marine_boating` | `grid=BD17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** In a harbor, two blocks drop: the light blue is denser than water, the heavy red less dense.
- **C2:** In a harbor, two blocks drop: the light red is denser than water, the heavy blue less dense.
- **T1:** The red block floats on top.
- **T2:** The blue block floats on top.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `BD17b` (conflicting, floating block second); completes 2×2 grid with `BD17a`, `BD17b`, `BD17e`.

### BD17g (`weight_vs_density` | `heavy_vs_light_object_lake` | `weight_density_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=BD17c` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Into a calm lake, a heavy solid object less dense than water is placed by Sam.
- **C2:** Into a calm lake, a light solid object denser than water is placed by Sam.
- **T1:** The object stays afloat.
- **T2:** The object sinks down.
- **Notes:** 16w / 15w; 4w / 4w. Matched passive-voice twin of `BD17c`, holding targets fixed.

### BD17h (`weight_vs_density` | `heavy_jug_vs_light_coin_tub` | `weight_density_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=BD17d` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** In a full bathtub, Maya puts a hefty sealed empty jug onto the water.
- **C2:** In a full bathtub, Maya puts a featherweight tiny metal coin onto the water.
- **T1:** It bobs happily on top.
- **T2:** It plunges straight down below.
- **Notes:** 14w / 14w; 5w / 5w. Matched context-wording synonym twin of `BD17d` (`releases ... heavy/light on` ↔ `puts ... hefty/featherweight onto`), holding targets fixed.

### BD17i (`weight_vs_density` | `heavy_vs_light_object_lake` | `weight_density_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=BD17c` | `medium=liquid` | `setting=nature_outdoors`)
- **C1:** Into a calm lake, Sam placed a heavy solid object less dense than water.
- **C2:** Into a calm lake, Sam placed a light solid object denser than water.
- **T1:** The object stayed afloat.
- **T2:** The object sank down.
- **Notes:** 14w / 13w; 4w / 4w. Matched past-tense twin of `BD17c`.

---

### Sub-scenario 5.2: `size_vs_buoyancy` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Visual size does not determine buoyancy in either liquids or gases—a huge less-dense object floats or rises while a tiny denser object sinks or falls.*

### BD18a (`size_vs_buoyancy` | `blocks_size_buoyancy_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=BD18b` | `medium=liquid` | `setting=pool_recreation` | `grid=BD18` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** In a pool, two blocks drop: the tiny brown is less dense than water, the huge gray denser.
- **C2:** In a pool, two blocks drop: the tiny gray is less dense than water, the huge brown denser.
- **T1:** The brown block floats at the surface.
- **T2:** The gray block floats at the surface.
- **Notes:** 18w / 18w; 7w / 7w. Density-grounded aligned-cue baseline paired with `BD18b` on identical targets (zero material lookup).

### BD18b (`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=BD18a` | `medium=liquid` | `setting=pool_recreation` | `grid=BD18` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** In a pool, two blocks drop: the huge brown is less dense than water, the tiny gray denser.
- **C2:** In a pool, two blocks drop: the huge gray is less dense than water, the tiny brown denser.
- **T1:** The brown block floats at the surface.
- **T2:** The gray block floats at the surface.
- **Notes:** 18w / 18w; 7w / 7w. Conflicting-cue twin of `BD18a` on identical targets; defeats a `huge → sinks, tiny → floats` heuristic; parent for `BD18e`.

### BD18c (`size_vs_buoyancy` | `huge_vs_tiny_cube_vat` | `size_density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Placed in a deep water tank, a huge cube is less dense than water.
- **C2:** Placed in a deep water tank, a tiny cube is denser than water.
- **T1:** The cube stays on the surface.
- **T2:** The cube drops to the bottom.
- **Notes:** 14w / 13w; 6w / 6w. Single-object density-grounded conflicting dissociation opposing size against relative density; parent for `BD18f`.

### BD18d (`size_vs_buoyancy` | `huge_vs_tiny_balloon_gas_park` | `size_density_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** In calm outdoor air, Eli releases a huge balloon holding gas far less dense than air.
- **C2:** In calm outdoor air, Eli releases a tiny balloon holding gas far denser than air.
- **T1:** The balloon rises into the sky.
- **T2:** The balloon falls to the grass.
- **Notes:** 16w / 15w; 6w / 6w. Gas-medium size-vs-buoyancy dissociation extending Skill 5 beyond water to air; parent for past-tense `BD18g`.

### BD18e (`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=BD18b` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** In a pool, two blocks drop: the huge brown is less dense than water, the tiny gray denser.
- **C2:** In a pool, two blocks drop: the huge gray is less dense than water, the tiny brown denser.
- **T1:** The gray block sinks to the bottom.
- **T2:** The brown block sinks to the bottom.
- **Notes:** 18w / 18w; 7w / 7w. Matched `target_polarity` twin of conflicting `BD18b`, querying the tiny sinking block on identical contexts.

### BD18f (`size_vs_buoyancy` | `huge_vs_tiny_cube_vat` | `size_density_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=BD18c` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Placed in a deep water tank, a huge cube is less dense than water.
- **C2:** Placed in a deep water tank, a tiny cube is denser than water.
- **T1:** The cube remains afloat.
- **T2:** The cube sinks underwater.
- **Notes:** 14w / 13w; 4w / 4w. Matched target-synonym twin of `BD18c`, paraphrasing the motion outcome without leaking size/density cues.

### BD18g (`size_vs_buoyancy` | `huge_vs_tiny_balloon_gas_park` | `size_density_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=BD18d` | `medium=gas` | `setting=nature_outdoors`)
- **C1:** In calm outdoor air, Eli released a huge balloon holding gas far less dense than air.
- **C2:** In calm outdoor air, Eli released a tiny balloon holding gas far denser than air.
- **T1:** The balloon rose into the sky.
- **T2:** The balloon fell to the grass.
- **Notes:** 16w / 15w; 6w / 6w. Matched past-tense twin of `BD18d`.

### BD18h (`size_vs_buoyancy` | `blocks_size_buoyancy_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=BD18a` | `medium=liquid` | `setting=pool_recreation` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=BD18` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** In a pool, two blocks drop: the huge gray is denser than water, the tiny brown less dense.
- **C2:** In a pool, two blocks drop: the huge brown is denser than water, the tiny gray less dense.
- **T1:** The brown block floats at the surface.
- **T2:** The gray block floats at the surface.
- **Notes:** 18w / 18w; 7w / 7w. Matched to `BD18a`. Reverse the order of the two objects.

### BD18i (`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=BD18b` | `medium=liquid` | `setting=pool_recreation` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=BD18` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** In a pool, two blocks drop: the tiny gray is denser than water, the huge brown less dense.
- **C2:** In a pool, two blocks drop: the tiny brown is denser than water, the huge gray less dense.
- **T1:** The brown block floats at the surface.
- **T2:** The gray block floats at the surface.
- **Notes:** 18w / 18w; 7w / 7w. Matched to `BD18b`. Reverse the order of the two objects.

---

### Sub-scenario 5.3: `solid_vs_hollow_density` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Even a substance denser than water floats when shaped into a thin upright bowl or hollow sealed container trapping air—dissociating raw material density from overall bulk density.*

### BD19a (`solid_vs_hollow_density` | `dense_clay_ball_vs_bowl_water` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Maya shapes dense clay into a solid ball and sets it upright on calm water.
- **C2:** Maya shapes dense clay into a thin bowl and sets it upright on calm water.
- **T1:** The clay sinks under.
- **T2:** The clay stays afloat.
- **Notes:** 15w / 15w; 4w / 4w. Same-mass, same-material shaping dissociation specifying `"dense clay"` and `"upright on calm water"`; parent for `BD19f`.

### BD19b (`solid_vs_hollow_density` | `dense_boxes_solid_vs_hollow_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Both boxes use material denser than water. The navy box is solid. The sealed, thin-walled maroon box contains only air.
- **C2:** Both boxes use material denser than water. The maroon box is solid. The sealed, thin-walled navy box contains only air.
- **T1:** The maroon box floats.
- **T2:** The navy box floats.
- **Notes:** 20w / 20w; 4w / 4w. The thin walls and trapped air support floating under everyday conditions. Parent for `BD19e`.

### BD19c (`solid_vs_hollow_density` | `steel_billet_vs_hull_harbor` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Lowered upright onto calm bay water, a dense steel block is solid all the way through.
- **C2:** Lowered upright onto calm bay water, a dense steel hull is hollow and empty inside.
- **T1:** The steel plunges to the seabed.
- **T2:** The steel rides on the surface.
- **Notes:** 16w / 15w; 6w / 6w. Marine-hull dissociation explaining why hollow steel boats float while solid steel sinks; parent for `BD19g`.

### BD19d (`solid_vs_hollow_density` | `dense_metal_lump_vs_sealed_ball_pool` | `shape_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=liquid` | `setting=pool_recreation`)
- **C1:** Leo places a solid steel ball on the surface of a calm pool.
- **C2:** Leo places a sealed, thin-walled, air-filled steel ball on the surface of a calm pool.
- **T1:** The ball sinks to the bottom.
- **T2:** The ball bobs on the surface.
- **Notes:** 13w / 15w; 6w / 6w. Both balls are steel. The thin shell traps a large volume of air.

### BD19e (`solid_vs_hollow_density` | `dense_boxes_solid_vs_hollow_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=BD19b` | `medium=liquid` | `setting=workshop_utility`)
- **C1:** Both boxes use material denser than water. The navy box is solid. The sealed, thin-walled maroon box contains only air.
- **C2:** Both boxes use material denser than water. The maroon box is solid. The sealed, thin-walled navy box contains only air.
- **T1:** The navy box sinks.
- **T2:** The maroon box sinks.
- **Notes:** 20w / 20w; 4w / 4w. Matched `target_polarity` twin of `BD19b`, querying the solid sinking box on identical contexts.

### BD19f (`solid_vs_hollow_density` | `dense_clay_ball_vs_bowl_water` | `shape_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=BD19a` | `medium=liquid` | `setting=household_kitchen`)
- **C1:** Maya forms dense clay into a solid sphere and places it upright on calm water.
- **C2:** Maya forms dense clay into a thin cup and places it upright on calm water.
- **T1:** The clay sinks under.
- **T2:** The clay stays afloat.
- **Notes:** 15w / 15w; 4w / 4w. Matched context-wording synonym twin of `BD19a` (`shapes ... ball/bowl ... sets` ↔ `forms ... sphere/cup ... places`), holding targets fixed.

### BD19g (`solid_vs_hollow_density` | `steel_billet_vs_hull_harbor` | `shape_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=BD19c` | `medium=liquid` | `setting=marine_boating`)
- **C1:** Lowered upright onto calm bay water, a dense steel block is solid all the way through.
- **C2:** Lowered upright onto calm bay water, a dense steel hull is hollow and empty inside.
- **T1:** The steel does not ride on the surface.
- **T2:** The steel does not plunge to the seabed.
- **Notes:** 16w / 15w; 8w / 8w. Matched negated-target twin of `BD19c`, holding contexts fixed with zero negation in contexts.

---

### Sub-scenario 5.4: `falling_in_air_vs_floating_in_water` (6 pairs: 4 core + 2 ctrl)
*Plain goal: Falling in air does not imply sinking in water—an object less dense than water falls when released in air yet floats or rises when released in water, unlike a denser object that goes down in both.*

### BD20a (`falling_in_air_vs_floating_in_water` | `block_less_dense_air_vs_river` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=mixed` | `setting=nature_outdoors`)
- **C1:** Eli lets go of a solid block less dense than water high in open air.
- **C2:** Eli lets go of a solid block less dense than water deep under a river.
- **T1:** The block falls downward.
- **T2:** The block rises upward.
- **Notes:** 15w / 15w; 4w / 4w. Zero-trivia cross-medium dissociation holding the release verb (`lets go of`) identical across air vs. water; parent for `BD20f`.

### BD20b (`falling_in_air_vs_floating_in_water` | `cubes_fall_air_rise_water_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=mixed` | `setting=workshop_utility`)
- **C1:** Both fall in air; released underwater, the crimson cube is less dense than water and the violet is denser.
- **C2:** Both fall in air; released underwater, the violet cube is less dense than water and the crimson is denser.
- **T1:** The crimson cube rises to the surface.
- **T2:** The violet cube rises to the surface.
- **Notes:** 19w / 19w; 7w / 7w. Density-grounded exact word-bag swap (`crimson` ↔ `violet`) stating both fall in air before testing underwater reversal; parent for `BD20e`.

### BD20c (`falling_in_air_vs_floating_in_water` | `empty_jar_air_vs_tub_kitchen` | `medium_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `medium=mixed` | `setting=household_kitchen`)
- **C1:** Nora lets go of a sealed empty jar high in kitchen air.
- **C2:** Nora lets go of a sealed empty jar deep inside a filled tub.
- **T1:** The jar drops straight down.
- **T2:** The jar pops straight up.
- **Notes:** 12w / 13w; 5w / 5w. Household air-vs-water reversal on the exact same sealed empty jar.

### BD20d (`falling_in_air_vs_floating_in_water` | `dock_wood_vs_iron_air_water_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `medium=mixed` | `setting=marine_boating`)
- **C1:** Both solid blocks fall in air. Sam releases the striped wooden block and the spotted iron block underwater.
- **C2:** Both solid blocks fall in air. Sam releases the spotted wooden block and the striped iron block underwater.
- **T1:** The striped block floats back up.
- **T2:** The spotted block floats back up.
- **Notes:** 18w / 18w; 6w / 6w. Both blocks are solid. Ordinary dry wood rises in water while solid iron sinks.

### BD20e (`falling_in_air_vs_floating_in_water` | `cubes_fall_air_rise_water_swap` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=BD20b` | `medium=mixed` | `setting=workshop_utility`)
- **C1:** Both fall in air; released underwater, the crimson cube is less dense than water and the violet is denser.
- **C2:** Both fall in air; released underwater, the violet cube is less dense than water and the crimson is denser.
- **T1:** The crimson cube pops upward.
- **T2:** The violet cube pops upward.
- **Notes:** 19w / 19w; 5w / 5w. Matched target-synonym twin of `BD20b`, holding contexts fixed.

### BD20f (`falling_in_air_vs_floating_in_water` | `block_less_dense_air_vs_river` | `medium_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=BD20a` | `medium=mixed` | `setting=nature_outdoors`)
- **C1:** Eli lets go of a solid block less dense than water high in open air.
- **C2:** Eli lets go of a solid block less dense than water deep under a river.
- **T1:** The block does not rise upward.
- **T2:** The block does not fall downward.
- **Notes:** 15w / 15w; 6w / 6w. Matched negated-target twin of `BD20a`, holding contexts fixed with zero negation in contexts.
