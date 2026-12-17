# Physical dynamics: buoyancy_and_density

Compiled release `physical_dynamics_v0_4` containing **147 pairs** across **1 family**, **5 skills**, **20 sub-scenarios**, and **80 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `buoyancy_and_density` | `floating_and_sinking_in_liquids` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `buoyancy_and_density` | `hollow_filled_and_trapped_air` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `buoyancy_and_density` | `air_buoyancy_and_rising_gases` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `buoyancy_and_density` | `medium_density_and_buoyant_support` | 4 | 16 | 29 (16 + 13) | 20.00% |
| `buoyancy_and_density` | `buoyancy_and_density_dissociation` | 4 | 16 | 31 (16 + 15) | 20.00% |

## Family: `buoyancy_and_density` (80 scenes, 147 pairs)

### BD01a (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `marker_density_harbor_dock` | design=`density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/12, T:6/6 | tier=`lexical_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Maya drops a solid marker less dense than water off a harbor dock.

**Context2:** Maya drops a solid marker denser than water off a harbor dock.

**Target1:** The marker floats at the surface.

**Target2:** The marker sinks to the bottom.

Review: 13w / 12w; 6w / 6w. Explicit relative-density baseline in a harbor setting; parent for `BD01f`.

### BD01b (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `wood_vs_iron_block_pond` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Sam tosses a dry pine block into a deep forest pond.

**Context2:** Sam tosses a solid iron block into a deep forest pond.

**Target1:** The block stays afloat overhead.

**Target2:** The block plunges to the mud.

Review: 11w / 11w; 5w / 6w. Universal everyday nature baseline holding target noun (`The block`) fixed; parent for `BD01g`.

### BD01c (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `tile_density_wash_vat` | design=`density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed gently in a water tank, a sample tile is lighter per volume than water.

**Context2:** Placed gently in a water tank, a sample tile is heavier per volume than water.

**Target1:** The tile remains buoyant near the top.

**Target2:** The tile settles all the way down.

Review: 15w / 15w; 7w / 7w. Expresses relative density without the word `"dense"` (`lighter/heavier per volume`) in a workshop tank scene.

### BD01d (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `plugs_density_sink_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Placed in a full sink, the red plug is denser than water and the blue is less dense.

**Context2:** Placed in a full sink, the blue plug is denser than water and the red is less dense.

**Target1:** The blue plug stays floating.

**Target2:** The red plug stays floating.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) querying the second-mentioned buoyant plug; parent for `BD01e`.

### BD01e (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `plugs_density_sink_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`household_kitchen` | medium=`liquid` | matched=`BD01d` | parent=`BD01d`)

**Context1:** Placed in a full sink, the blue plug is less dense than water and the red is denser.

**Context2:** Placed in a full sink, the red plug is less dense than water and the blue is denser.

**Target1:** The blue plug stays floating.

**Target2:** The red plug stays floating.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD01d`, preserving every word while naming the buoyant plug first.

### BD01f (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `marker_density_harbor_dock` | design=`density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/14, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`marine_boating` | medium=`liquid` | matched=`BD01a` | parent=`BD01a`)

**Context1:** A solid marker less dense than water is dropped off a harbor dock by Maya.

**Context2:** A solid marker denser than water is dropped off a harbor dock by Maya.

**Target1:** The marker floats at the surface.

**Target2:** The marker sinks to the bottom.

Review: 15w / 14w; 6w / 6w. Matched passive-voice twin of `BD01a`, holding targets fixed.

### BD01g (skill=`floating_and_sinking_in_liquids` | sub=`relative_density_float_vs_sink` | `wood_vs_iron_block_pond` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD01b` | parent=`BD01b`)

**Context1:** Sam pitches a dry cedar block into a deep forest pond.

**Context2:** Sam pitches a solid steel block into a deep forest pond.

**Target1:** The block stays afloat overhead.

**Target2:** The block plunges to the mud.

Review: 11w / 11w; 5w / 6w. Matched context-wording synonym twin of `BD01b` (`tosses ... pine/iron` ↔ `pitches ... cedar/steel`), holding targets fixed.

### BD02a (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `beach_vs_bowling_ball_pool` | design=`object_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** At the bottom of a pool, Eli lets go of an inflated beach ball.

**Context2:** At the bottom of a pool, Eli lets go of a solid bowling ball.

**Target1:** The ball rises straight to the surface.

**Target2:** The ball stays put on the floor.

Review: 14w / 14w; 7w / 7w. Grounded everyday pool contrast keeping target noun (`The ball`) fixed; parent for `BD02f`.

### BD02b (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `toy_duck_density_tub` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Deep in a filled bathtub, Nora releases a toy duck less dense than water.

**Context2:** Deep in a filled bathtub, Nora releases a toy duck denser than water.

**Target1:** The toy pops up quickly.

**Target2:** The toy stays down below.

Review: 14w / 13w; 5w / 5w. Explicit relative-density submerged-release scene in a bathtub; parent for `BD02g`.

### BD02c (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `branch_vs_rock_riverbed` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Pinned to a riverbed, a dry cedar stick breaks loose into the water.

**Context2:** Pinned to a riverbed, a heavy stone slab breaks loose into the water.

**Target1:** It rises upward toward the surface.

**Target2:** It remains down on the riverbed.

Review: 13w / 13w; 6w / 6w. Non-human nature scene using neutral `"It"` in targets.

### BD02d (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `buoys_pier_underwater_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Released underwater by a pier, the green buoy is denser than water and the yellow is less dense.

**Context2:** Released underwater by a pier, the yellow buoy is denser than water and the green is less dense.

**Target1:** The yellow buoy shoots upward.

**Target2:** The green buoy shoots upward.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`green` ↔ `yellow`) isolating upward buoyant rise from submerged release; parent for `BD02e`.

### BD02e (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `buoys_pier_underwater_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`marine_boating` | medium=`liquid` | matched=`BD02d` | parent=`BD02d`)

**Context1:** Released underwater by a pier, the yellow buoy is less dense than water and the green is denser.

**Context2:** Released underwater by a pier, the green buoy is less dense than water and the yellow is denser.

**Target1:** The yellow buoy shoots upward.

**Target2:** The green buoy shoots upward.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD02d`, preserving every word while naming the rising buoy first.

### BD02f (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `beach_vs_bowling_ball_pool` | design=`object_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`pool_recreation` | medium=`liquid` | matched=`BD02a` | parent=`BD02a`)

**Context1:** At the bottom of a pool, Eli lets go of an inflated beach ball.

**Context2:** At the bottom of a pool, Eli lets go of a solid bowling ball.

**Target1:** The ball shoots up to the top.

**Target2:** The ball rests still at the base.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `BD02a`, holding contexts fixed.

### BD02g (skill=`floating_and_sinking_in_liquids` | sub=`submerged_rise_vs_stay_down` | `toy_duck_density_tub` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:7/7 | control=`target_form` | target_form=`negated` | setting=`household_kitchen` | medium=`liquid` | matched=`BD02b` | parent=`BD02b`)

**Context1:** Deep in a filled bathtub, Nora releases a toy duck less dense than water.

**Context2:** Deep in a filled bathtub, Nora releases a toy duck denser than water.

**Target1:** The toy does not stay down below.

**Target2:** The toy does not pop up quickly.

Review: 14w / 13w; 7w / 7w. Matched negated-target twin of `BD02b`, holding contexts fixed with zero negation in contexts.

### BD03a (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oil_vs_honey_water_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Ana pours cooking oil slowly into a tall glass of cold water.

**Context2:** Ana pours thick honey slowly into a tall glass of cold water.

**Target1:** A thin layer forms on top.

**Target2:** A thick pool gathers underneath.

Review: 12w / 12w; 6w / 5w. Everyday kitchen layering contrast with varied non-pronoun target structure; parent for `BD03f`.

### BD03b (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `air_bubbles_vs_sand_pond` | design=`substance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Halfway down a deep pond, trapped air escapes in tiny bubbles.

**Context2:** Halfway down a deep pond, coarse gravel spills from a torn sack.

**Target1:** It travels upward toward the surface.

**Target2:** It drops downward toward the mud.

Review: 11w / 12w; 6w / 6w. Nature scene contrasting buoyant rising gas bubbles against dense sinking gravel underwater; parent for `BD03g`.

### BD03c (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `diver_bubbles_vs_weights_pool` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/7 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Underwater in a calm pool, a swimmer releases tiny air bubbles.

**Context2:** Underwater in a calm pool, a swimmer releases small metal coins.

**Target1:** They drift straight upward to the top.

**Target2:** They sink straight down to the floor.

Review: 11w / 11w; 7w / 7w. Swimming-pool contrast holding verb (`releases`) fixed between air bubbles and metal coins; parent for past-tense `BD03h`.

### BD03d (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oils_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** In a water vat, the white oil is less dense than water and the black oil is denser.

**Context2:** In a water vat, the black oil is less dense than water and the white oil is denser.

**Target1:** The white oil gathers at the top.

**Target2:** The black oil gathers at the top.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`white` ↔ `black`); using `oil` naturally entails immiscibility with water; parent for `BD03e`.

### BD03e (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oils_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_utility` | medium=`liquid` | matched=`BD03d` | parent=`BD03d`)

**Context1:** In a water vat, the white oil is less dense than water and the black oil is denser.

**Context2:** In a water vat, the black oil is less dense than water and the white oil is denser.

**Target1:** The black oil settles at the bottom.

**Target2:** The white oil settles at the bottom.

Review: 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `BD03d`, querying the denser sinking oil on identical contexts.

### BD03f (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `oil_vs_honey_water_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_kitchen` | medium=`liquid` | matched=`BD03a` | parent=`BD03a`)

**Context1:** Ana streams vegetable oil gently into a tall glass of cold water.

**Context2:** Ana streams dark syrup gently into a tall glass of cold water.

**Target1:** A thin layer forms on top.

**Target2:** A thick pool gathers underneath.

Review: 12w / 12w; 6w / 5w. Matched context-wording synonym twin of `BD03a` (`pours ... cooking oil/thick honey slowly` ↔ `streams ... vegetable oil/dark syrup gently`), holding targets fixed.

### BD03g (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `air_bubbles_vs_sand_pond` | design=`substance_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:8/8 | control=`target_form` | target_form=`negated` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD03b` | parent=`BD03b`)

**Context1:** Halfway down a deep pond, trapped air escapes in tiny bubbles.

**Context2:** Halfway down a deep pond, coarse gravel spills from a torn sack.

**Target1:** It does not drop downward toward the mud.

**Target2:** It does not travel upward toward the surface.

Review: 11w / 12w; 8w / 8w. Matched negated-target twin of `BD03b`, holding contexts fixed with zero negation in contexts.

### BD03h (skill=`floating_and_sinking_in_liquids` | sub=`fluid_and_bubble_layering` | `diver_bubbles_vs_weights_pool` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/7 | control=`tense` | tense=`past` | setting=`pool_recreation` | medium=`liquid` | matched=`BD03c` | parent=`BD03c`)

**Context1:** Underwater in a calm pool, a swimmer released tiny air bubbles.

**Context2:** Underwater in a calm pool, a swimmer released small metal coins.

**Target1:** They drifted straight upward to the top.

**Target2:** They sank straight down to the floor.

Review: 11w / 11w; 7w / 7w. Matched past-tense twin of `BD03c`.

### BD04a (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `cube_lake_float_sink_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Sam places a solid cube in a calm lake. It stays right at the surface.

**Context2:** Sam places a solid cube in a calm lake. It settles down on the lakebed.

**Target1:** The cube is less dense than water.

**Target2:** The cube is denser than water.

Review: 15w / 15w; 7w / 6w. Reverse diagnostic inferring relative density directly from floating vs. settling on the lakebed; parent for `BD04f`.

### BD04b (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `oil_vat_layer_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Poured into a clear water tank, a sample oil collects along the upper surface.

**Context2:** Poured into a clear water tank, a sample oil settles along the lower floor.

**Target1:** The oil has lower density than water.

**Target2:** The oil has higher density than water.

Review: 14w / 14w; 7w / 7w. Liquid-layering reverse diagnostic using `lower`/`higher density`; parent for past-tense `BD04g`.

### BD04c (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `balls_pool_rise_sink_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Released underwater in a deep pool, the striped ball pops to the surface and the spotted rests on the floor.

**Context2:** Released underwater in a deep pool, the spotted ball pops to the surface and the striped rests on the floor.

**Target1:** The striped ball is less dense than water.

**Target2:** The spotted ball is less dense than water.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (`striped` ↔ `spotted`) reverse diagnostic inferring relative density from rising vs. staying down.

### BD04d (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `harbor_markers_float_sink_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Dropped off a boat, the brown marker sinks out of sight while the gray marker bobs on top.

**Context2:** Dropped off a boat, the gray marker sinks out of sight while the brown marker bobs on top.

**Target1:** The brown marker is denser than water.

**Target2:** The gray marker is denser than water.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) reverse diagnostic querying the denser sinking marker; parent for `BD04e`.

### BD04e (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `harbor_markers_float_sink_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`marine_boating` | medium=`liquid` | matched=`BD04d` | parent=`BD04d`)

**Context1:** Dropped off a boat, the brown marker sinks out of sight while the gray marker bobs on top.

**Context2:** Dropped off a boat, the gray marker sinks out of sight while the brown marker bobs on top.

**Target1:** The gray marker is less dense than water.

**Target2:** The brown marker is less dense than water.

Review: 18w / 18w; 8w / 8w. Matched `target_polarity` twin of `BD04d`, querying the floating marker on identical contexts.

### BD04f (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `cube_lake_float_sink_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD04a` | parent=`BD04a`)

**Context1:** Sam places a solid cube in a calm lake. It stays right at the surface.

**Context2:** Sam places a solid cube in a calm lake. It settles down on the lakebed.

**Target1:** The cube has lower density than water.

**Target2:** The cube has higher density than water.

Review: 15w / 15w; 7w / 7w. Matched target-synonym twin of `BD04a`, holding contexts fixed.

### BD04g (skill=`floating_and_sinking_in_liquids` | sub=`reverse_liquid_buoyancy_inference` | `oil_vat_layer_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:14/14, T:7/7 | control=`tense` | tense=`past` | setting=`workshop_utility` | medium=`liquid` | matched=`BD04b` | parent=`BD04b`)

**Context1:** Poured into a clear water tank, a sample oil collected along the upper surface.

**Context2:** Poured into a clear water tank, a sample oil settled along the lower floor.

**Target1:** The oil had lower density than water.

**Target2:** The oil had higher density than water.

Review: 14w / 14w; 7w / 7w. Matched past-tense twin of `BD04b`.

### BD05a (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | tier=`lexical_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Maya seals an empty glass jar tightly and drops it in a deep tub.

**Context2:** Maya seals a sand-filled glass jar tightly and drops it in a deep tub.

**Target1:** The jar floats on the water.

**Target2:** The jar sinks to the bottom.

Review: 14w / 14w; 6w / 6w. Same-container baseline contrasting trapped air against dense sand filling; parent for `BD05f` and `BD05g`.

### BD05b (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `canteen_air_vs_pebbles_river` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Eli screws the cap onto an empty metal canteen and drops it in a river.

**Context2:** Eli screws the cap onto a pebble-filled metal canteen and drops it in a river.

**Target1:** The canteen stays buoyant on top.

**Target2:** The canteen plunges down to rock.

Review: 15w / 15w; 6w / 6w. Outdoor river scene contrasting an air-filled vs. pebble-filled sealed metal canteen.

### BD05c (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `jug_empty_vs_stones_pool` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Tossed into a swimming pool, a tightly capped jug holds only air inside.

**Context2:** Tossed into a swimming pool, a tightly capped jug holds packed wet sand.

**Target1:** The jug stays above water.

**Target2:** The jug drops to the floor.

Review: 13w / 13w; 5w / 6w. Poolside scene testing trapped air vs. packed wet sand inside a capped jug.

### BD05d (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `drums_empty_vs_gravel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Two sealed steel drums drop into water. The tan drum is empty and the pink drum is full of gravel.

**Context2:** Two sealed steel drums drop into water. The pink drum is empty and the tan drum is full of gravel.

**Target1:** The tan drum stays afloat.

**Target2:** The pink drum stays afloat.

Review: 20w / 20w; 5w / 5w. A full gravel load contrasts with an empty sealed drum. Parent for `BD05e`.

### BD05e (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `drums_empty_vs_gravel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_utility` | medium=`liquid` | matched=`BD05d` | parent=`BD05d`)

**Context1:** Two sealed steel drums drop into water. The pink drum is full of gravel and the tan drum is empty.

**Context2:** Two sealed steel drums drop into water. The tan drum is full of gravel and the pink drum is empty.

**Target1:** The tan drum stays afloat.

**Target2:** The pink drum stays afloat.

Review: 20w / 20w; 5w / 5w. Mention-order twin of `BD05d`. The empty drum is named second.

### BD05f (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_kitchen` | medium=`liquid` | matched=`BD05a` | parent=`BD05a`)

**Context1:** Maya closes an empty glass jar tightly and places it in a deep tub.

**Context2:** Maya closes a sand-filled glass jar tightly and places it in a deep tub.

**Target1:** The jar floats on the water.

**Target2:** The jar sinks to the bottom.

Review: 14w / 14w; 6w / 6w. Matched context-wording synonym twin of `BD05a` (`seals ... drops` ↔ `closes ... places`), holding targets fixed.

### BD05g (skill=`hollow_filled_and_trapped_air` | sub=`empty_sealed_vs_filled_containers` | `glass_jar_empty_vs_sand` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/6 | control=`tense` | tense=`past` | setting=`household_kitchen` | medium=`liquid` | matched=`BD05a` | parent=`BD05a`)

**Context1:** Maya sealed an empty glass jar tightly and dropped it in a deep tub.

**Context2:** Maya sealed a sand-filled glass jar tightly and dropped it in a deep tub.

**Target1:** The jar floated on the water.

**Target2:** The jar sank to the bottom.

Review: 14w / 14w; 6w / 6w. Matched past-tense twin of `BD05a`.

### BD06a (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `rowboat_dry_vs_flooded_bay` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** An open metal rowboat sits dry and upright on a calm deep bay.

**Context2:** An open metal rowboat fills completely with water on a calm deep bay.

**Target1:** The rowboat stays on the surface.

**Target2:** The rowboat drops below the surface.

Review: 13w / 13w; 6w / 6w. Upright metal hull on calm water avoids foam-core canoe or tipping ambiguities; parent for `BD06f`.

### BD06b (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `skiff_bailed_vs_swamped_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:4/4 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Resting upright on a calm lake, a thin iron skiff keeps its hull dry.

**Context2:** Resting upright on a calm lake, a thin iron skiff takes on water until flooded.

**Target1:** The skiff stays afloat.

**Target2:** The skiff sinks under.

Review: 14w / 15w; 4w / 4w. Lake scene contrasting a dry hull against a flooded hull; parent for `BD06g`.

### BD06c (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `tin_pan_dry_vs_water_filled_vat` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/16, T:6/6 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed upright on a still water tank, an open steel pan holds only air.

**Context2:** Placed upright on a still water tank, an open steel pan is filled to the brim.

**Target1:** The pan rides above the waterline.

**Target2:** The pan drops beneath the waterline.

Review: 14w / 16w; 6w / 6w. Workshop water-tank scene explicitly specifying upright placement on still water; parent for `BD06h`.

### BD06d (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `bowls_dry_vs_flooded_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Upright in a deep sink, the purple steel bowl stays dry inside while the teal fills with water.

**Context2:** Upright in a deep sink, the teal steel bowl stays dry inside while the purple fills with water.

**Target1:** The teal bowl sinks down.

**Target2:** The purple bowl sinks down.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) specifying upright bowls and querying the second-mentioned flooded bowl; parent for `BD06e`.

### BD06e (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `bowls_dry_vs_flooded_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | setting=`household_kitchen` | medium=`liquid` | matched=`BD06d` | parent=`BD06d`)

**Context1:** Upright in a deep sink, the teal steel bowl fills with water while the purple stays dry inside.

**Context2:** Upright in a deep sink, the purple steel bowl fills with water while the teal stays dry inside.

**Target1:** The teal bowl sinks down.

**Target2:** The purple bowl sinks down.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD06d`, preserving every word while naming the flooded bowl first.

### BD06f (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `rowboat_dry_vs_flooded_bay` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`marine_boating` | medium=`liquid` | matched=`BD06a` | parent=`BD06a`)

**Context1:** An open metal rowboat rests dry and upright on a calm deep bay.

**Context2:** An open metal rowboat floods completely with water on a calm deep bay.

**Target1:** The rowboat stays on the surface.

**Target2:** The rowboat drops below the surface.

Review: 13w / 13w; 6w / 6w. Matched context-wording synonym twin of `BD06a` (`sits`/`fills` ↔ `rests`/`floods`), holding targets fixed.

### BD06g (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `skiff_bailed_vs_swamped_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD06b` | parent=`BD06b`)

**Context1:** Resting upright on a calm lake, a thin iron skiff keeps its hull dry.

**Context2:** Resting upright on a calm lake, a thin iron skiff takes on water until flooded.

**Target1:** The skiff stays on top.

**Target2:** The skiff goes under water.

Review: 14w / 15w; 5w / 5w. Matched target-synonym twin of `BD06b`, holding contexts fixed.

### BD06h (skill=`hollow_filled_and_trapped_air` | sub=`hull_floating_vs_flooding` | `tin_pan_dry_vs_water_filled_vat` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/16, T:8/8 | control=`target_form` | target_form=`negated` | setting=`workshop_utility` | medium=`liquid` | matched=`BD06c` | parent=`BD06c`)

**Context1:** Placed upright on a still water tank, an open steel pan holds only air.

**Context2:** Placed upright on a still water tank, an open steel pan is filled to the brim.

**Target1:** The pan does not drop beneath the waterline.

**Target2:** The pan does not ride above the waterline.

Review: 14w / 16w; 8w / 8w. Matched negated-target twin of `BD06c`, holding contexts fixed with zero negation in contexts.

### BD07a (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `rubber_tube_full_vs_empty_pool` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** The inner tube's rubber is denser than water. Nora drops the fully inflated tube into a pool.

**Context2:** The inner tube's rubber is denser than water. Nora drops the fully deflated tube into a pool.

**Target1:** The tube floats on the surface.

**Target2:** The tube sinks to the bottom.

Review: 17w / 17w; 6w / 6w. The rubber itself is denser than water. Inflation lowers the overall density. Parent for `BD07f`.

### BD07b (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `dry_bag_inflated_vs_flat_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Carrying a metal lantern inside, a sealed waterproof bag is puffed full of air on a lake.

**Context2:** Carrying a metal lantern inside, a sealed waterproof bag is pressed flat of air on a lake.

**Target1:** The bag remains above water.

**Target2:** The bag disappears under water.

Review: 17w / 17w; 5w / 5w. Enclosed metal lantern ensures sinking once trapped air is squeezed out; parent for `BD07g`.

### BD07c (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `pouch_air_vs_flat_wash_tub` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Tied around a metal spoon, a sealed plastic pouch is blown full of air in a tub.

**Context2:** Tied around a metal spoon, a sealed plastic pouch is squeezed flat of air in a tub.

**Target1:** The pouch bobs on top.

**Target2:** The pouch drops right down.

Review: 17w / 17w; 5w / 5w. Kitchen tub scene where the enclosed metal spoon guarantees sinking once air is removed; parent for past-tense `BD07h`.

### BD07d (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `floats_pumped_vs_leaked_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Two rubber floats carry metal anchors; the navy float stays pumped tight and the maroon leaks all its air.

**Context2:** Two rubber floats carry metal anchors; the maroon float stays pumped tight and the navy leaks all its air.

**Target1:** The navy float stays above water.

**Target2:** The maroon float stays above water.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`navy` ↔ `maroon`); attached metal anchors make sinking upon air loss strictly entailed; parent for `BD07e`.

### BD07e (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `floats_pumped_vs_leaked_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`marine_boating` | medium=`liquid` | matched=`BD07d` | parent=`BD07d`)

**Context1:** Two rubber floats carry metal anchors; the navy float stays pumped tight and the maroon leaks all its air.

**Context2:** Two rubber floats carry metal anchors; the maroon float stays pumped tight and the navy leaks all its air.

**Target1:** The maroon float sinks below water.

**Target2:** The navy float sinks below water.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD07d`, querying the deflated sinking float on identical contexts.

### BD07f (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `rubber_tube_full_vs_empty_pool` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`pool_recreation` | medium=`liquid` | matched=`BD07a` | parent=`BD07a`)

**Context1:** The inner tube's rubber is denser than water. The fully inflated tube is dropped into a pool by Nora.

**Context2:** The inner tube's rubber is denser than water. The fully deflated tube is dropped into a pool by Nora.

**Target1:** The tube floats on the surface.

**Target2:** The tube sinks to the bottom.

Review: 19w / 19w; 6w / 6w. Passive counterpart of `BD07a` with the same material density and targets.

### BD07g (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `dry_bag_inflated_vs_flat_lake` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | control=`target_form` | target_form=`negated` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD07b` | parent=`BD07b`)

**Context1:** Carrying a metal lantern inside, a sealed waterproof bag is puffed full of air on a lake.

**Context2:** Carrying a metal lantern inside, a sealed waterproof bag is pressed flat of air on a lake.

**Target1:** The bag does not disappear under water.

**Target2:** The bag does not remain above water.

Review: 17w / 17w; 7w / 7w. Matched negated-target twin of `BD07b`, holding contexts fixed with zero negation in contexts.

### BD07h (skill=`hollow_filled_and_trapped_air` | sub=`inflated_vs_deflated_buoyancy` | `pouch_air_vs_flat_wash_tub` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | control=`tense` | tense=`past` | setting=`household_kitchen` | medium=`liquid` | matched=`BD07c` | parent=`BD07c`)

**Context1:** Tied around a metal spoon, a sealed plastic pouch was blown full of air in a tub.

**Context2:** Tied around a metal spoon, a sealed plastic pouch was squeezed flat of air in a tub.

**Target1:** The pouch bobbed on top.

**Target2:** The pouch dropped right down.

Review: 17w / 17w; 5w / 5w. Matched past-tense twin of `BD07c`.

### BD08a (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `glass_bottle_pond_contents_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Eli tosses a capped glass bottle into a pond. It bobs high on the water.

**Context2:** Eli tosses a capped glass bottle into a pond. It plunges straight to the mud.

**Target1:** The bottle is empty inside.

**Target2:** The bottle is full inside.

Review: 15w / 15w; 5w / 5w. Reverse diagnostic inferring air-filled vs. filled interior on a capped glass bottle; parent for `BD08f`.

### BD08b (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `metal_skiff_harbor_flood_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Left tied in a calm harbor, an open steel skiff rides high on the surface.

**Context2:** Left tied in a calm harbor, an open steel skiff disappears down to the harbor floor.

**Target1:** The skiff kept water out.

**Target2:** The skiff flooded with water.

Review: 15w / 16w; 5w / 5w. Reverse diagnostic inferring dry vs. flooded open steel hull from floating high vs. disappearing underwater.

### BD08c (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `steel_tins_tank_contents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Set in a deep vat, two sealed steel tins split: the crimson floats on top, the violet sinks down.

**Context2:** Set in a deep vat, two sealed steel tins split: the violet floats on top, the crimson sinks down.

**Target1:** The crimson tin is empty inside.

**Target2:** The violet tin is empty inside.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) reverse diagnostic inferring which sealed steel tin traps air; parent for `BD08e`.

### BD08d (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `tin_boats_pool_flood_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Two open tin boats enter a pool; the dotted stays on top and the plain rests on the floor.

**Context2:** Two open tin boats enter a pool; the plain stays on top and the dotted rests on the floor.

**Target1:** The plain boat filled with water.

**Target2:** The dotted boat filled with water.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`dotted` ↔ `plain`) reverse diagnostic inferring which open metal boat flooded.

### BD08e (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `steel_tins_tank_contents_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_utility` | medium=`liquid` | matched=`BD08c` | parent=`BD08c`)

**Context1:** Set in a deep vat, two sealed steel tins split: the crimson floats on top, the violet sinks down.

**Context2:** Set in a deep vat, two sealed steel tins split: the violet floats on top, the crimson sinks down.

**Target1:** The violet tin is full inside.

**Target2:** The crimson tin is full inside.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD08c`, querying the filled sinking tin on identical contexts.

### BD08f (skill=`hollow_filled_and_trapped_air` | sub=`reverse_container_state_inference` | `glass_bottle_pond_contents_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD08a` | parent=`BD08a`)

**Context1:** Eli tosses a capped glass bottle into a pond. It bobs high on the water.

**Context2:** Eli tosses a capped glass bottle into a pond. It plunges straight to the mud.

**Target1:** The bottle traps only air inside.

**Target2:** The bottle holds dense matter inside.

Review: 15w / 15w; 6w / 6w. Matched target-synonym twin of `BD08a`, holding contexts fixed.

### BD09a (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloon_gas_density_room` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:6/6 | tier=`lexical_baseline` | setting=`household_kitchen` | medium=`gas`)

**Context1:** In a calm room, Maya releases a balloon filled with gas far less dense than air.

**Context2:** In a calm room, Maya releases a balloon filled with gas far denser than air.

**Target1:** The balloon rises to the ceiling.

**Target2:** The balloon sinks to the floor.

Review: 16w / 15w; 6w / 6w. Explicit relative-density baseline in air with zero chemistry trivia; parent for `BD09f`.

### BD09b (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `weather_balloon_gas_workshop` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:6/6 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`gas`)

**Context1:** Inside a tall hall, Ben lets go of a thin bag holding gas much lighter than air.

**Context2:** Inside a tall hall, Ben lets go of a thin bag holding gas much heavier than air.

**Target1:** The bag climbs toward the roof.

**Target2:** The bag settles toward the ground.

Review: 17w / 17w; 6w / 6w. Uses `much lighter`/`heavier than air` for a thin gas bag inside a tall hall; parent for `BD09h`.

### BD09c (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `harbor_signal_balloon_gas` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`marine_boating` | medium=`gas`)

**Context1:** On a calm deck, Ana releases a signal balloon filled with light helium gas.

**Context2:** On a calm deck, Ana releases a signal balloon filled with ordinary breath air.

**Target1:** The balloon drifts up skyward.

**Target2:** The balloon drops down deckward.

Review: 14w / 14w; 5w / 5w. Familiar everyday `helium` vs. `breath air` contrast on a boat deck; parent for `BD09g`.

### BD09d (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloons_helium_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`pool_recreation` | medium=`gas`)

**Context1:** At a park fair, Sam releases two balloons; the purple holds helium and the teal holds regular air.

**Context2:** At a park fair, Sam releases two balloons; the teal holds helium and the purple holds regular air.

**Target1:** The purple balloon floats skyward.

**Target2:** The teal balloon floats skyward.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) contrasting helium against regular air; parent for `BD09e`.

### BD09e (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloons_helium_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`pool_recreation` | medium=`gas` | matched=`BD09d` | parent=`BD09d`)

**Context1:** At a park fair, Sam releases two balloons; the teal holds regular air and the purple holds helium.

**Context2:** At a park fair, Sam releases two balloons; the purple holds regular air and the teal holds helium.

**Target1:** The purple balloon floats skyward.

**Target2:** The teal balloon floats skyward.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `BD09d`, preserving every word while naming the rising helium balloon second.

### BD09f (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `balloon_gas_density_room` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:18/17, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household_kitchen` | medium=`gas` | matched=`BD09a` | parent=`BD09a`)

**Context1:** In a calm room, a balloon filled with gas far less dense than air is released by Maya.

**Context2:** In a calm room, a balloon filled with gas far denser than air is released by Maya.

**Target1:** The balloon rises to the ceiling.

**Target2:** The balloon sinks to the floor.

Review: 18w / 17w; 6w / 6w. Matched passive-voice twin of `BD09a`, holding targets fixed.

### BD09g (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `harbor_signal_balloon_gas` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`marine_boating` | medium=`gas` | matched=`BD09c` | parent=`BD09c`)

**Context1:** On a calm deck, Ana frees a signal balloon holding light helium gas.

**Context2:** On a calm deck, Ana frees a signal balloon holding ordinary breath air.

**Target1:** The balloon drifts up skyward.

**Target2:** The balloon drops down deckward.

Review: 13w / 13w; 5w / 5w. Matched context-wording synonym twin of `BD09c` (`releases ... filled with` ↔ `frees ... holding`), holding targets fixed.

### BD09h (skill=`air_buoyancy_and_rising_gases` | sub=`lighter_vs_heavier_than_air_gas` | `weather_balloon_gas_workshop` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:8/8 | control=`target_form` | target_form=`negated` | setting=`workshop_utility` | medium=`gas` | matched=`BD09b` | parent=`BD09b`)

**Context1:** Inside a tall hall, Ben lets go of a thin bag holding gas much lighter than air.

**Context2:** Inside a tall hall, Ben lets go of a thin bag holding gas much heavier than air.

**Target1:** The bag does not settle toward the ground.

**Target2:** The bag does not climb toward the roof.

Review: 17w / 17w; 8w / 8w. Matched negated-target twin of `BD09b`, holding contexts fixed with zero negation in contexts.

### BD10a (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `hot_air_balloon_burner_field` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** Hovering in cool air, a hot-air balloon's burner blasts strong heat into its canopy.

**Context2:** Hovering in cool air, a hot-air balloon's burner shuts off so its canopy cools.

**Target1:** The balloon climbs higher.

**Target2:** The balloon drops lower.

Review: 14w / 14w; 4w / 4w. `"Hovering in cool air"` ensures room to climb or drop cleanly; parent for `BD10f`.

### BD10b (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `kettle_steam_vs_chilled_mist_kitchen` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`gas`)

**Context1:** In a chilly kitchen, hot steam puffs out from a boiling kettle spout.

**Context2:** In a chilly kitchen, frigid mist spills out from an open freezer door.

**Target1:** The plume curls up toward the ceiling.

**Target2:** The plume sinks down toward the floor.

Review: 13w / 13w; 7w / 7w. Everyday kitchen thermal-air-buoyancy contrast using neutral `"The plume"` so temperature cues never echo.

### BD10c (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `festival_lantern_flame_vs_out` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:4/4 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`gas`)

**Context1:** Floating overhead on a cool night, a paper lantern keeps its inner air hot.

**Context2:** Floating overhead on a cool night, a paper lantern loses heat as its air cools.

**Target1:** The lantern rises higher.

**Target2:** The lantern sinks lower.

Review: 14w / 15w; 4w / 4w. Airborne paper lantern testing warming vs. cooling trapped air; parent for `BD10g`.

### BD10d (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `sky_lanterns_hot_vs_cool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`marine_boating` | medium=`gas`)

**Context1:** By a cool harbor, two paper lanterns are released; the tan holds hot air and the pink cool air.

**Context2:** By a cool harbor, two paper lanterns are released; the pink holds hot air and the tan cool air.

**Target1:** The tan lantern drifts upward.

**Target2:** The pink lantern drifts upward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`tan` ↔ `pink`) testing thermal air buoyancy over a cool harbor; parent for `BD10e`.

### BD10e (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `sky_lanterns_hot_vs_cool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`marine_boating` | medium=`gas` | matched=`BD10d` | parent=`BD10d`)

**Context1:** By a cool harbor, two paper lanterns are released; the pink holds cool air and the tan hot air.

**Context2:** By a cool harbor, two paper lanterns are released; the tan holds cool air and the pink hot air.

**Target1:** The tan lantern drifts upward.

**Target2:** The pink lantern drifts upward.

Review: 19w / 19w; 5w / 5w. Strict mention-order twin of `BD10d`, preserving every word while naming the rising hot-air lantern second.

### BD10f (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `hot_air_balloon_burner_field` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature_outdoors` | medium=`gas` | matched=`BD10a` | parent=`BD10a`)

**Context1:** Hovering in cool air, a hot-air balloon's burner blasts strong heat into its canopy.

**Context2:** Hovering in cool air, a hot-air balloon's burner shuts off so its canopy cools.

**Target1:** The balloon rises upward.

**Target2:** The balloon descends downward.

Review: 14w / 14w; 4w / 4w. Matched target-synonym twin of `BD10a`, holding contexts fixed.

### BD10g (skill=`air_buoyancy_and_rising_gases` | sub=`heated_air_vs_cool_air_buoyancy` | `festival_lantern_flame_vs_out` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | control=`target_form` | target_form=`negated` | setting=`pool_recreation` | medium=`gas` | matched=`BD10c` | parent=`BD10c`)

**Context1:** Floating overhead on a cool night, a paper lantern keeps its inner air hot.

**Context2:** Floating overhead on a cool night, a paper lantern loses heat as its air cools.

**Target1:** The lantern does not sink lower.

**Target2:** The lantern does not rise higher.

Review: 14w / 15w; 6w / 6w. Matched negated-target twin of `BD10c`, holding contexts fixed with zero negation in contexts.

### BD11a (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `dock_post_balloon_snap` | design=`content_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`gas`)

**Context1:** Tied high on a dock post, a helium balloon snaps free.

**Context2:** Tied high on a dock post, a water-filled balloon snaps free.

**Target1:** The balloon shoots into the sky.

**Target2:** The balloon plunges to the dock.

Review: 11w / 11w; 6w / 6w. Neutral tether framing gives room to rise or fall without hinting direction; parent for past-tense `BD11g`.

### BD11b (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `rafter_balloon_unclipped_workshop` | design=`density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`gas`)

**Context1:** Clipped mid-wall in a high shed, a balloon holding gas less dense than air slips loose.

**Context2:** Clipped mid-wall in a high shed, a balloon holding gas denser than air slips loose.

**Target1:** It drifts straight up to the roof.

**Target2:** It falls straight down to the floor.

Review: 16w / 15w; 7w / 7w. Explicit relative-density release from mid-wall height in a workshop shed.

### BD11c (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `fence_balloon_untied_park` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** Leo unties a balloon full of lighter-than-air gas from a tall park post.

**Context2:** Leo unties a balloon full of plain breath air from a tall park post.

**Target1:** The balloon rises away overhead.

**Target2:** The balloon tumbles toward grass.

Review: 13w / 14w; 5w / 5w. Outdoor park release contrasting lighter-than-air gas against plain breath air; parent for `BD11f`.

### BD11d (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `hook_balloons_snap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`household_kitchen` | medium=`gas`)

**Context1:** Tied to a high hook, two balloons snap loose; the striped holds lighter-than-air gas and the spotted regular air.

**Context2:** Tied to a high hook, two balloons snap loose; the spotted holds lighter-than-air gas and the striped regular air.

**Target1:** The spotted balloon drops downward.

**Target2:** The striped balloon drops downward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`striped` ↔ `spotted`) querying the second-mentioned sinking balloon; parent for `BD11e`.

### BD11e (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `hook_balloons_snap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`household_kitchen` | medium=`gas` | matched=`BD11d` | parent=`BD11d`)

**Context1:** Tied to a high hook, two balloons snap loose; the striped holds lighter-than-air gas and the spotted regular air.

**Context2:** Tied to a high hook, two balloons snap loose; the spotted holds lighter-than-air gas and the striped regular air.

**Target1:** The striped balloon floats upward.

**Target2:** The spotted balloon floats upward.

Review: 19w / 19w; 5w / 5w. Matched `target_polarity` twin of `BD11d`, querying the rising balloon on identical contexts.

### BD11f (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `fence_balloon_untied_park` | design=`content_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature_outdoors` | medium=`gas` | matched=`BD11c` | parent=`BD11c`)

**Context1:** Leo unfastens a balloon packed with lighter-than-air gas from a tall park post.

**Context2:** Leo unfastens a balloon packed with plain breath air from a tall park post.

**Target1:** The balloon rises away overhead.

**Target2:** The balloon tumbles toward grass.

Review: 13w / 14w; 5w / 5w. Matched context-wording synonym twin of `BD11c` (`unties ... full of` ↔ `unfastens ... packed with`), holding targets fixed.

### BD11g (skill=`air_buoyancy_and_rising_gases` | sub=`untethered_release_in_air` | `dock_post_balloon_snap` | design=`content_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`marine_boating` | medium=`gas` | matched=`BD11a` | parent=`BD11a`)

**Context1:** Tied high on a dock post, a helium balloon snapped free.

**Context2:** Tied high on a dock post, a water-filled balloon snapped free.

**Target1:** The balloon shot into the sky.

**Target2:** The balloon plunged to the dock.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `BD11a`.

### BD12a (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:10/9 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`gas`)

**Context1:** In a still workshop, Eli releases a sealed balloon. It rises straight to the rafters.

**Context2:** In a still workshop, Eli releases a sealed balloon. It sinks straight to the floor.

**Target1:** The balloon as a whole is less dense than air.

**Target2:** The balloon as a whole is denser than air.

Review: 15w / 15w; 10w / 9w. Infer the overall density of the sealed balloon, including its contents and skin.

### BD12b (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `hot_air_balloon_climb_drop_reverse` | design=`outcome_swap__temperature_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`gas`)

**Context1:** Airborne above a cool field, a hot-air balloon begins climbing steadily skyward.

**Context2:** Airborne above a cool field, a hot-air balloon begins sinking steadily groundward.

**Target1:** The air inside its canopy grew warmer.

**Target2:** The air inside its canopy grew cooler.

Review: 12w / 12w; 7w / 7w. Reverse thermal-buoyancy diagnostic inferring canopy warming vs. cooling from climbing vs. sinking.

### BD12c (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `lanterns_warm_air_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** Released in cool night air, the crimson paper lantern rises skyward and the violet drops to the grass.

**Context2:** Released in cool night air, the violet paper lantern rises skyward and the crimson drops to the grass.

**Target1:** The crimson lantern holds warmer air.

**Target2:** The violet lantern holds warmer air.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`crimson` ↔ `violet`) reverse diagnostic inferring warmer trapped air; parent for `BD12e`.

### BD12d (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `kitchen_balloons_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`household_kitchen` | medium=`gas`)

**Context1:** Let go indoors, the brown balloon hugs the ceiling while the gray balloon rests on the tiles.

**Context2:** Let go indoors, the gray balloon hugs the ceiling while the brown balloon rests on the tiles.

**Target1:** The gray balloon is denser overall.

**Target2:** The brown balloon is denser overall.

Review: 17w / 17w; 6w / 6w. The comparison concerns each balloon as a whole.

### BD12e (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `lanterns_warm_air_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature_outdoors` | medium=`gas` | matched=`BD12c` | parent=`BD12c`)

**Context1:** Released in cool night air, the crimson paper lantern rises skyward and the violet drops to the grass.

**Context2:** Released in cool night air, the violet paper lantern rises skyward and the crimson drops to the grass.

**Target1:** The violet lantern holds cooler air.

**Target2:** The crimson lantern holds cooler air.

Review: 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `BD12c`, querying the sinking cooler-air lantern on identical contexts.

### BD12f (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:11/11 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_utility` | medium=`gas` | matched=`BD12a` | parent=`BD12a`)

**Context1:** In a still workshop, Eli releases a sealed balloon. It rises straight to the rafters.

**Context2:** In a still workshop, Eli releases a sealed balloon. It sinks straight to the floor.

**Target1:** The entire balloon weighs less than an equal volume of air.

**Target2:** The entire balloon weighs more than an equal volume of air.

Review: 15w / 15w; 11w / 11w. Matched target-synonym twin of `BD12a`, holding contexts fixed.

### BD12g (skill=`air_buoyancy_and_rising_gases` | sub=`reverse_air_buoyancy_inference` | `workshop_balloon_density_reverse` | design=`outcome_swap__density_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:15/15, T:10/9 | control=`tense` | tense=`past` | setting=`workshop_utility` | medium=`gas` | matched=`BD12a` | parent=`BD12a`)

**Context1:** In a still workshop, Eli released a sealed balloon. It rose straight to the rafters.

**Context2:** In a still workshop, Eli released a sealed balloon. It sank straight to the floor.

**Target1:** The balloon as a whole was less dense than air.

**Target2:** The balloon as a whole was denser than air.

Review: 15w / 15w; 10w / 9w. Infer the overall density of the sealed balloon, including its contents and skin.

### BD13a (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `bead_liquid_density_glass` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:6/6 | tier=`lexical_baseline` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Maya drops a small bead into a liquid denser than the bead.

**Context2:** Maya drops a small bead into a liquid less dense than the bead.

**Target1:** The bead floats near the top.

**Target2:** The bead sinks to the bottom.

Review: 12w / 13w; 6w / 6w. Explicit relational-medium baseline requiring zero material trivia; parent for `BD13f`.

### BD13b (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `swimmer_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/9, T:7/7 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** A swimmer lies back in very salty dense sea water.

**Context2:** A swimmer lies back in plain fresh river water.

**Target1:** The swimmer floats higher in the water.

**Target2:** The swimmer sits lower in the water.

Review: 10w / 9w; 7w / 7w. Universal saltwater-vs-freshwater buoyancy scene grounded explicitly with `"dense"`; parent for `BD13h`.

### BD13c (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `ship_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** A loaded freighter sails from a fresh river into denser salt sea water.

**Context2:** A loaded freighter sails from denser salt sea water into a fresh river.

**Target1:** The ship now rides slightly higher.

**Target2:** The ship now rides slightly lower.

Review: 13w / 13w; 6w / 6w. Before→after harbor/river transition using `"now"` so `"higher"`/`"lower"` is non-dangling; parent for `BD13g`.

### BD13d (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `beads_liquid_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Matching beads enter two vats; the navy liquid is denser than a bead and the maroon is less dense.

**Context2:** Matching beads enter two vats; the maroon liquid is denser than a bead and the navy is less dense.

**Target1:** The bead floats in the navy liquid.

**Target2:** The bead floats in the maroon liquid.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`navy` ↔ `maroon`) stating liquid density relative to the bead; parent for `BD13e`.

### BD13e (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `beads_liquid_density_vat_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_utility` | medium=`liquid` | matched=`BD13d` | parent=`BD13d`)

**Context1:** Matching beads enter two vats; the maroon liquid is less dense than a bead and the navy is denser.

**Context2:** Matching beads enter two vats; the navy liquid is less dense than a bead and the maroon is denser.

**Target1:** The bead floats in the navy liquid.

**Target2:** The bead floats in the maroon liquid.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `BD13d`, preserving every word while naming the denser floating-bead liquid second.

### BD13f (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `bead_liquid_density_glass` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_kitchen` | medium=`liquid` | matched=`BD13a` | parent=`BD13a`)

**Context1:** Maya places a small bead in a fluid denser than the bead.

**Context2:** Maya places a small bead in a fluid less dense than the bead.

**Target1:** The bead floats near the top.

**Target2:** The bead sinks to the bottom.

Review: 12w / 13w; 6w / 6w. Matched context-wording synonym twin of `BD13a` (`drops ... into a liquid` ↔ `places ... in a fluid`), holding targets fixed.

### BD13g (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `ship_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`marine_boating` | medium=`liquid` | matched=`BD13c` | parent=`BD13c`)

**Context1:** A loaded freighter sails from a fresh river into denser salt sea water.

**Context2:** A loaded freighter sails from denser salt sea water into a fresh river.

**Target1:** The hull now sits higher in water.

**Target2:** The hull now sits lower in water.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `BD13c`, holding contexts fixed.

### BD13h (skill=`medium_density_and_buoyant_support` | sub=`denser_vs_less_dense_liquid_medium` | `swimmer_salty_sea_vs_fresh_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/9, T:9/9 | control=`target_form` | target_form=`negated` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD13b` | parent=`BD13b`)

**Context1:** A swimmer lies back in very salty dense sea water.

**Context2:** A swimmer lies back in plain fresh river water.

**Target1:** The swimmer does not sit lower in the water.

**Target2:** The swimmer does not float higher in the water.

Review: 10w / 9w; 9w / 9w. Matched negated-target twin of `BD13b`, holding contexts fixed with zero negation in contexts.

### BD14a (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `rock_lowered_vs_lifted_lake` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/16, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`mixed`)

**Context1:** Wading in a lake, Eli lowers a heavy rock from the air beneath the water.

**Context2:** Wading in a lake, Eli lifts a heavy rock from beneath the water into the air.

**Target1:** The rock suddenly feels lighter.

**Target2:** The rock suddenly feels heavier.

Review: 15w / 16w; 5w / 5w. Before→after cross-medium transition makes `"lighter"`/`"heavier"` physically exact even for a heavy rock; parent for `BD14f`.

### BD14b (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `anchor_raised_from_harbor` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`marine_boating` | medium=`mixed`)

**Context1:** Hauling a heavy iron anchor, Leo pulls it out of the harbor into open air.

**Context2:** Lowering a heavy iron anchor, Leo dips it from open air down into the harbor.

**Target1:** The rope now feels a stronger tug.

**Target2:** The rope now feels a weaker tug.

Review: 15w / 15w; 7w / 7w. Marine anchor cross-medium scene using `"now"`; parent for past-tense `BD14g`.

### BD14c (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `pot_dipped_vs_lifted_sink` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:17/19, T:7/7 | tier=`simple_baseline` | setting=`household_kitchen` | medium=`mixed`)

**Context1:** The sealed metal pot would sink if released. Sam lowers it fully underwater and holds it still.

**Context2:** The sealed metal pot would sink if released. Sam lifts it clear of the water and holds it still.

**Target1:** Holding the pot now takes less strain.

**Target2:** Holding the pot now takes more strain.

Review: 17w / 19w; 7w / 7w. Compare stationary support after immersion and removal. The sealed pot has negative buoyancy.

### BD14d (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `diving_bricks_pool_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`pool_recreation` | medium=`mixed`)

**Context1:** Nora keeps a dotted brick underwater and raises an equally weighted plain brick into the air.

**Context2:** Nora keeps a plain brick underwater and raises an equally weighted dotted brick into the air.

**Target1:** The dotted brick feels lighter to hold.

**Target2:** The plain brick feels lighter to hold.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`dotted` ↔ `plain`) with natural inline equivalence phrasing; parent for `BD14e`.

### BD14e (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `diving_bricks_pool_vs_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:16/16, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`pool_recreation` | medium=`mixed` | matched=`BD14d` | parent=`BD14d`)

**Context1:** Nora keeps a dotted brick underwater and raises an equally weighted plain brick into the air.

**Context2:** Nora keeps a plain brick underwater and raises an equally weighted dotted brick into the air.

**Target1:** The plain brick feels heavier to hold.

**Target2:** The dotted brick feels heavier to hold.

Review: 16w / 16w; 7w / 7w. Matched `target_polarity` twin of `BD14d`, querying the air-held heavier brick on identical contexts.

### BD14f (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `rock_lowered_vs_lifted_lake` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/16, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature_outdoors` | medium=`mixed` | matched=`BD14a` | parent=`BD14a`)

**Context1:** Wading in a lake, Eli dips a heavy rock from the air under the water.

**Context2:** Wading in a lake, Eli raises a heavy rock from under the water into the air.

**Target1:** The rock suddenly feels lighter.

**Target2:** The rock suddenly feels heavier.

Review: 15w / 16w; 5w / 5w. Matched context-wording synonym twin of `BD14a` (`lowers`/`lifts ... beneath` ↔ `dips`/`raises ... under`), holding targets fixed.

### BD14g (skill=`medium_density_and_buoyant_support` | sub=`buoyant_support_and_apparent_weight` | `anchor_raised_from_harbor` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | control=`tense` | tense=`past` | setting=`marine_boating` | medium=`mixed` | matched=`BD14b` | parent=`BD14b`)

**Context1:** Hauling a heavy iron anchor, Leo pulled it out of the harbor into open air.

**Context2:** Lowering a heavy iron anchor, Leo dipped it from open air down into the harbor.

**Target1:** The rope then felt a stronger tug.

**Target2:** The rope then felt a weaker tug.

Review: 15w / 15w; 7w / 7w. Matched past-tense twin of `BD14b`.

### BD15a (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `barge_stack_vs_unload_harbor` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:8/8 | tier=`lexical_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Dock workers stack heavy steel crates onto a floating cargo barge.

**Context2:** Dock workers unload heavy steel crates off a floating cargo barge.

**Target1:** The barge now sits deeper in the water.

**Target2:** The barge now rides higher in the water.

Review: 11w / 11w; 8w / 8w. Harbor cargo-barge baseline with `"now"` making the draft-depth shift explicit; parent for `BD15f`.

### BD15b (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `canoe_campers_board_vs_step_out` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Two campers step into a floating canoe beside a quiet riverbank.

**Context2:** Two campers step out of a floating canoe onto a quiet riverbank.

**Target1:** The canoe settles lower now.

**Target2:** The canoe rises higher now.

Review: 11w / 12w; 5w / 5w. Outdoor canoe loading/unloading scene with crisp trailing `"now"`.

### BD15c (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `tray_weights_added_vs_removed_tub` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Ana sets heavy brass nuts onto a wide tray floating in a wash tank.

**Context2:** Ana lifts heavy brass nuts off a wide tray floating in a wash tank.

**Target1:** The tray now sinks lower in the tank.

**Target2:** The tray now floats higher in the tank.

Review: 14w / 14w; 8w / 8w. Workshop wash-tank scene contrasting adding vs. removing load; parent for `BD15g`.

### BD15d (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `rafts_gear_vs_empty_pool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** On a calm pool, two matching rafts float; the striped carries heavy gear and the spotted sits empty.

**Context2:** On a calm pool, two matching rafts float; the spotted carries heavy gear and the striped sits empty.

**Target1:** The striped raft sits deeper in water.

**Target2:** The spotted raft sits deeper in water.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (`striped` ↔ `spotted`) on matching pool rafts; parent for `BD15e`.

### BD15e (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `rafts_gear_vs_empty_pool_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`pool_recreation` | medium=`liquid` | matched=`BD15d` | parent=`BD15d`)

**Context1:** On a calm pool, two matching rafts float; the spotted sits empty and the striped carries heavy gear.

**Context2:** On a calm pool, two matching rafts float; the striped sits empty and the spotted carries heavy gear.

**Target1:** The striped raft sits deeper in water.

**Target2:** The spotted raft sits deeper in water.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `BD15d`, preserving every word while naming the loaded deeper raft second.

### BD15f (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `barge_stack_vs_unload_harbor` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/8 | control=`context_voice` | context_voice=`passive` | setting=`marine_boating` | medium=`liquid` | matched=`BD15a` | parent=`BD15a`)

**Context1:** Heavy steel crates are stacked onto a floating cargo barge by dock workers.

**Context2:** Heavy steel crates are unloaded off a floating cargo barge by dock workers.

**Target1:** The barge now sits deeper in the water.

**Target2:** The barge now rides higher in the water.

Review: 13w / 13w; 8w / 8w. Matched passive-voice twin of `BD15a`, holding targets fixed.

### BD15g (skill=`medium_density_and_buoyant_support` | sub=`floating_load_and_draft_depth` | `tray_weights_added_vs_removed_tub` | design=`load_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`target_form` | target_form=`negated` | setting=`workshop_utility` | medium=`liquid` | matched=`BD15c` | parent=`BD15c`)

**Context1:** Ana sets heavy brass nuts onto a wide tray floating in a wash tank.

**Context2:** Ana lifts heavy brass nuts off a wide tray floating in a wash tank.

**Target1:** The tray does not float higher in the tank.

**Target2:** The tray does not sink lower in the tank.

Review: 14w / 14w; 9w / 9w. Matched negated-target twin of `BD15c`, holding contexts fixed with zero negation in contexts.

### BD16a (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `barge_draft_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Docked in a calm harbor, a flat cargo barge rides very deep in the water.

**Context2:** Docked in a calm harbor, a flat cargo barge rides very high on the water.

**Target1:** The barge carries a heavy load.

**Target2:** The barge carries a light load.

Review: 15w / 15w; 6w / 6w. Reverse diagnostic inferring cargo load from floating draft depth; parent for `BD16f`.

### BD16b (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `toy_boat_pool_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Floating on a pool, Maya's toy raft sits almost up to its rim in water.

**Context2:** Floating on a pool, Maya's toy raft rides high with most of its hull dry.

**Target1:** The raft is heavily loaded.

**Target2:** The raft is lightly loaded.

Review: 15w / 15w; 5w / 5w. Poolside reverse diagnostic inferring load from draft height; parent for past-tense `BD16g`.

### BD16c (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `bead_two_jars_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Tested in two clear jars, the same bead floats in the tan jar and sinks in the pink jar.

**Context2:** Tested in two clear jars, the same bead floats in the pink jar and sinks in the tan jar.

**Target1:** The tan jar holds a denser liquid.

**Target2:** The pink jar holds a denser liquid.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`tan` ↔ `pink`) reverse diagnostic inferring which jar contains the denser liquid without food trivia.

### BD16d (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `block_two_vats_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed in separate vats, the same rubber plug sinks in the purple liquid and floats in the teal liquid.

**Context2:** Placed in separate vats, the same rubber plug sinks in the teal liquid and floats in the purple liquid.

**Target1:** The teal liquid is denser.

**Target2:** The purple liquid is denser.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`purple` ↔ `teal`) querying the second-mentioned denser vat; parent for `BD16e`.

### BD16e (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `block_two_vats_density_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_utility` | medium=`liquid` | matched=`BD16d` | parent=`BD16d`)

**Context1:** Placed in separate vats, the same rubber plug sinks in the purple liquid and floats in the teal liquid.

**Context2:** Placed in separate vats, the same rubber plug sinks in the teal liquid and floats in the purple liquid.

**Target1:** The purple liquid is less dense.

**Target2:** The teal liquid is less dense.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `BD16d`, querying the less-dense liquid on identical contexts.

### BD16f (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `barge_draft_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`marine_boating` | medium=`liquid` | matched=`BD16a` | parent=`BD16a`)

**Context1:** Docked in a calm harbor, a flat cargo barge rides very deep in the water.

**Context2:** Docked in a calm harbor, a flat cargo barge rides very high on the water.

**Target1:** Heavy cargo weighs the barge down.

**Target2:** Little cargo weighs the barge down.

Review: 15w / 15w; 6w / 6w. Matched target-synonym twin of `BD16a`, holding contexts fixed.

### BD16g (skill=`medium_density_and_buoyant_support` | sub=`reverse_medium_or_load_inference` | `toy_boat_pool_load_reverse` | design=`outcome_swap__load_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:5/5 | control=`tense` | tense=`past` | setting=`pool_recreation` | medium=`liquid` | matched=`BD16b` | parent=`BD16b`)

**Context1:** Floating on a pool, Maya's toy raft sat almost up to its rim in water.

**Context2:** Floating on a pool, Maya's toy raft rode high with most of its hull dry.

**Target1:** The raft was heavily loaded.

**Target2:** The raft was lightly loaded.

Review: 15w / 15w; 5w / 5w. Matched past-tense twin of `BD16b`.

### BD17a (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | cue_alignment=`aligned` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`BD17b`)

**Context1:** In a harbor, two blocks drop: the light red is less dense than water, the heavy blue denser.

**Context2:** In a harbor, two blocks drop: the light blue is less dense than water, the heavy red denser.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `BD17b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `BD17b`, `BD17e`, `BD17f`.

### BD17b (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`BD17a`)

**Context1:** In a harbor, two blocks drop: the heavy red is less dense than water, the light blue denser.

**Context2:** In a harbor, two blocks drop: the heavy blue is less dense than water, the light red denser.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Conflicting-cue twin of `BD17a` on identical targets; defeats a `heavy → sinks, light → floats` heuristic.

### BD17c (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_vs_light_object_lake` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`liquid`)

**Context1:** Into a calm lake, Sam places a heavy solid object less dense than water.

**Context2:** Into a calm lake, Sam places a light solid object denser than water.

**Target1:** The object stays afloat.

**Target2:** The object sinks down.

Review: 14w / 13w; 4w / 4w. Single-object density-grounded conflicting baseline holding the placement verb (`places`) fixed; parent for `BD17g` and `BD17i`.

### BD17d (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_jug_vs_light_coin_tub` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** In a full bathtub, Maya releases a heavy sealed empty jug on the water.

**Context2:** In a full bathtub, Maya releases a light tiny metal coin on the water.

**Target1:** It bobs happily on top.

**Target2:** It plunges straight down below.

Review: 14w / 14w; 5w / 5w. Everyday household conflicting dissociation holding the verb (`releases`) fixed across both contexts; parent for `BD17h`.

### BD17e (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`BD17a, BD17f` | parent=`BD17a`)

**Context1:** In a harbor, two blocks drop: the heavy blue is denser than water, the light red less dense.

**Context2:** In a harbor, two blocks drop: the heavy red is denser than water, the light blue less dense.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `BD17a` (aligned, floating block second); completes 2×2 grid with `BD17a`, `BD17b`, `BD17f`.

### BD17f (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `blocks_weight_density_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid` | grid=`BD17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`BD17b, BD17e` | parent=`BD17b`)

**Context1:** In a harbor, two blocks drop: the light blue is denser than water, the heavy red less dense.

**Context2:** In a harbor, two blocks drop: the light red is denser than water, the heavy blue less dense.

**Target1:** The red block floats on top.

**Target2:** The blue block floats on top.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `BD17b` (conflicting, floating block second); completes 2×2 grid with `BD17a`, `BD17b`, `BD17e`.

### BD17g (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_vs_light_object_lake` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD17c` | parent=`BD17c`)

**Context1:** Into a calm lake, a heavy solid object less dense than water is placed by Sam.

**Context2:** Into a calm lake, a light solid object denser than water is placed by Sam.

**Target1:** The object stays afloat.

**Target2:** The object sinks down.

Review: 16w / 15w; 4w / 4w. Matched passive-voice twin of `BD17c`, holding targets fixed.

### BD17h (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_jug_vs_light_coin_tub` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid` | matched=`BD17d` | parent=`BD17d`)

**Context1:** In a full bathtub, Maya puts a hefty sealed empty jug onto the water.

**Context2:** In a full bathtub, Maya puts a featherweight tiny metal coin onto the water.

**Target1:** It bobs happily on top.

**Target2:** It plunges straight down below.

Review: 14w / 14w; 5w / 5w. Matched context-wording synonym twin of `BD17d` (`releases ... heavy/light on` ↔ `puts ... hefty/featherweight onto`), holding targets fixed.

### BD17i (skill=`buoyancy_and_density_dissociation` | sub=`weight_vs_density` | `heavy_vs_light_object_lake` | design=`weight_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:4/4 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature_outdoors` | medium=`liquid` | matched=`BD17c` | parent=`BD17c`)

**Context1:** Into a calm lake, Sam placed a heavy solid object less dense than water.

**Context2:** Into a calm lake, Sam placed a light solid object denser than water.

**Target1:** The object stayed afloat.

**Target2:** The object sank down.

Review: 14w / 13w; 4w / 4w. Matched past-tense twin of `BD17c`.

### BD18a (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`aligned` | setting=`pool_recreation` | medium=`liquid` | grid=`BD18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`BD18b`)

**Context1:** In a pool, two blocks drop: the tiny brown is less dense than water, the huge gray denser.

**Context2:** In a pool, two blocks drop: the tiny gray is less dense than water, the huge brown denser.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Density-grounded aligned-cue baseline paired with `BD18b` on identical targets (zero material lookup).

### BD18b (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid` | grid=`BD18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`BD18a`)

**Context1:** In a pool, two blocks drop: the huge brown is less dense than water, the tiny gray denser.

**Context2:** In a pool, two blocks drop: the huge gray is less dense than water, the tiny brown denser.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Conflicting-cue twin of `BD18a` on identical targets; defeats a `huge → sinks, tiny → floats` heuristic; parent for `BD18e`.

### BD18c (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_cube_vat` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Placed in a deep water tank, a huge cube is less dense than water.

**Context2:** Placed in a deep water tank, a tiny cube is denser than water.

**Target1:** The cube stays on the surface.

**Target2:** The cube drops to the bottom.

Review: 14w / 13w; 6w / 6w. Single-object density-grounded conflicting dissociation opposing size against relative density; parent for `BD18f`.

### BD18d (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_balloon_gas_park` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`gas`)

**Context1:** In calm outdoor air, Eli releases a huge balloon holding gas far less dense than air.

**Context2:** In calm outdoor air, Eli releases a tiny balloon holding gas far denser than air.

**Target1:** The balloon rises into the sky.

**Target2:** The balloon falls to the grass.

Review: 16w / 15w; 6w / 6w. Gas-medium size-vs-buoyancy dissociation extending Skill 5 beyond water to air; parent for past-tense `BD18g`.

### BD18e (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid` | matched=`BD18b` | parent=`BD18b`)

**Context1:** In a pool, two blocks drop: the huge brown is less dense than water, the tiny gray denser.

**Context2:** In a pool, two blocks drop: the huge gray is less dense than water, the tiny brown denser.

**Target1:** The gray block sinks to the bottom.

**Target2:** The brown block sinks to the bottom.

Review: 18w / 18w; 7w / 7w. Matched `target_polarity` twin of conflicting `BD18b`, querying the tiny sinking block on identical contexts.

### BD18f (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_cube_vat` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/13, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid` | matched=`BD18c` | parent=`BD18c`)

**Context1:** Placed in a deep water tank, a huge cube is less dense than water.

**Context2:** Placed in a deep water tank, a tiny cube is denser than water.

**Target1:** The cube remains afloat.

**Target2:** The cube sinks underwater.

Review: 14w / 13w; 4w / 4w. Matched target-synonym twin of `BD18c`, paraphrasing the motion outcome without leaking size/density cues.

### BD18g (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `huge_vs_tiny_balloon_gas_park` | design=`size_density_swap__concept_swap` | dir=`forward` | review=`A` | words=C:16/15, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature_outdoors` | medium=`gas` | matched=`BD18d` | parent=`BD18d`)

**Context1:** In calm outdoor air, Eli released a huge balloon holding gas far less dense than air.

**Context2:** In calm outdoor air, Eli released a tiny balloon holding gas far denser than air.

**Target1:** The balloon rose into the sky.

**Target2:** The balloon fell to the grass.

Review: 16w / 15w; 6w / 6w. Matched past-tense twin of `BD18d`.

### BD18h (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`pool_recreation` | medium=`liquid` | supplement=`dissociation` | grid=`BD18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`BD18a` | parent=`BD18a`)

**Context1:** In a pool, two blocks drop: the huge gray is denser than water, the tiny brown less dense.

**Context2:** In a pool, two blocks drop: the huge brown is denser than water, the tiny gray less dense.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Matched to `BD18a`. Reverse the order of the two objects.

### BD18i (skill=`buoyancy_and_density_dissociation` | sub=`size_vs_buoyancy` | `blocks_size_buoyancy_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid` | supplement=`dissociation` | grid=`BD18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`BD18b` | parent=`BD18b`)

**Context1:** In a pool, two blocks drop: the tiny gray is denser than water, the huge brown less dense.

**Context2:** In a pool, two blocks drop: the tiny brown is denser than water, the huge gray less dense.

**Target1:** The brown block floats at the surface.

**Target2:** The gray block floats at the surface.

Review: 18w / 18w; 7w / 7w. Matched to `BD18b`. Reverse the order of the two objects.

### BD19a (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_clay_ball_vs_bowl_water` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid`)

**Context1:** Maya shapes dense clay into a solid ball and sets it upright on calm water.

**Context2:** Maya shapes dense clay into a thin bowl and sets it upright on calm water.

**Target1:** The clay sinks under.

**Target2:** The clay stays afloat.

Review: 15w / 15w; 4w / 4w. Same-mass, same-material shaping dissociation specifying `"dense clay"` and `"upright on calm water"`; parent for `BD19f`.

### BD19b (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_boxes_solid_vs_hollow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:4/4 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid`)

**Context1:** Both boxes use material denser than water. The navy box is solid. The sealed, thin-walled maroon box contains only air.

**Context2:** Both boxes use material denser than water. The maroon box is solid. The sealed, thin-walled navy box contains only air.

**Target1:** The maroon box floats.

**Target2:** The navy box floats.

Review: 20w / 20w; 4w / 4w. The thin walls and trapped air support floating under everyday conditions. Parent for `BD19e`.

### BD19c (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `steel_billet_vs_hull_harbor` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid`)

**Context1:** Lowered upright onto calm bay water, a dense steel block is solid all the way through.

**Context2:** Lowered upright onto calm bay water, a dense steel hull is hollow and empty inside.

**Target1:** The steel plunges to the seabed.

**Target2:** The steel rides on the surface.

Review: 16w / 15w; 6w / 6w. Marine-hull dissociation explaining why hollow steel boats float while solid steel sinks; parent for `BD19g`.

### BD19d (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_metal_lump_vs_sealed_ball_pool` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`pool_recreation` | medium=`liquid`)

**Context1:** Leo places a solid steel ball on the surface of a calm pool.

**Context2:** Leo places a sealed, thin-walled, air-filled steel ball on the surface of a calm pool.

**Target1:** The ball sinks to the bottom.

**Target2:** The ball bobs on the surface.

Review: 13w / 15w; 6w / 6w. Both balls are steel. The thin shell traps a large volume of air.

### BD19e (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_boxes_solid_vs_hollow_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:4/4 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`liquid` | matched=`BD19b` | parent=`BD19b`)

**Context1:** Both boxes use material denser than water. The navy box is solid. The sealed, thin-walled maroon box contains only air.

**Context2:** Both boxes use material denser than water. The maroon box is solid. The sealed, thin-walled navy box contains only air.

**Target1:** The navy box sinks.

**Target2:** The maroon box sinks.

Review: 20w / 20w; 4w / 4w. Matched `target_polarity` twin of `BD19b`, querying the solid sinking box on identical contexts.

### BD19f (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `dense_clay_ball_vs_bowl_water` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`liquid` | matched=`BD19a` | parent=`BD19a`)

**Context1:** Maya forms dense clay into a solid sphere and places it upright on calm water.

**Context2:** Maya forms dense clay into a thin cup and places it upright on calm water.

**Target1:** The clay sinks under.

**Target2:** The clay stays afloat.

Review: 15w / 15w; 4w / 4w. Matched context-wording synonym twin of `BD19a` (`shapes ... ball/bowl ... sets` ↔ `forms ... sphere/cup ... places`), holding targets fixed.

### BD19g (skill=`buoyancy_and_density_dissociation` | sub=`solid_vs_hollow_density` | `steel_billet_vs_hull_harbor` | design=`shape_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/15, T:8/8 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`liquid` | matched=`BD19c` | parent=`BD19c`)

**Context1:** Lowered upright onto calm bay water, a dense steel block is solid all the way through.

**Context2:** Lowered upright onto calm bay water, a dense steel hull is hollow and empty inside.

**Target1:** The steel does not ride on the surface.

**Target2:** The steel does not plunge to the seabed.

Review: 16w / 15w; 8w / 8w. Matched negated-target twin of `BD19c`, holding contexts fixed with zero negation in contexts.

### BD20a (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `block_less_dense_air_vs_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`mixed`)

**Context1:** Eli lets go of a solid block less dense than water high in open air.

**Context2:** Eli lets go of a solid block less dense than water deep under a river.

**Target1:** The block falls downward.

**Target2:** The block rises upward.

Review: 15w / 15w; 4w / 4w. Zero-trivia cross-medium dissociation holding the release verb (`lets go of`) identical across air vs. water; parent for `BD20f`.

### BD20b (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `cubes_fall_air_rise_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`mixed`)

**Context1:** Both fall in air; released underwater, the crimson cube is less dense than water and the violet is denser.

**Context2:** Both fall in air; released underwater, the violet cube is less dense than water and the crimson is denser.

**Target1:** The crimson cube rises to the surface.

**Target2:** The violet cube rises to the surface.

Review: 19w / 19w; 7w / 7w. Density-grounded exact word-bag swap (`crimson` ↔ `violet`) stating both fall in air before testing underwater reversal; parent for `BD20e`.

### BD20c (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `empty_jar_air_vs_tub_kitchen` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/13, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_kitchen` | medium=`mixed`)

**Context1:** Nora lets go of a sealed empty jar high in kitchen air.

**Context2:** Nora lets go of a sealed empty jar deep inside a filled tub.

**Target1:** The jar drops straight down.

**Target2:** The jar pops straight up.

Review: 12w / 13w; 5w / 5w. Household air-vs-water reversal on the exact same sealed empty jar.

### BD20d (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `dock_wood_vs_iron_air_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`marine_boating` | medium=`mixed`)

**Context1:** Both solid blocks fall in air. Sam releases the striped wooden block and the spotted iron block underwater.

**Context2:** Both solid blocks fall in air. Sam releases the spotted wooden block and the striped iron block underwater.

**Target1:** The striped block floats back up.

**Target2:** The spotted block floats back up.

Review: 18w / 18w; 6w / 6w. Both blocks are solid. Ordinary dry wood rises in water while solid iron sinks.

### BD20e (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `cubes_fall_air_rise_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_utility` | medium=`mixed` | matched=`BD20b` | parent=`BD20b`)

**Context1:** Both fall in air; released underwater, the crimson cube is less dense than water and the violet is denser.

**Context2:** Both fall in air; released underwater, the violet cube is less dense than water and the crimson is denser.

**Target1:** The crimson cube pops upward.

**Target2:** The violet cube pops upward.

Review: 19w / 19w; 5w / 5w. Matched target-synonym twin of `BD20b`, holding contexts fixed.

### BD20f (skill=`buoyancy_and_density_dissociation` | sub=`falling_in_air_vs_floating_in_water` | `block_less_dense_air_vs_river` | design=`medium_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature_outdoors` | medium=`mixed` | matched=`BD20a` | parent=`BD20a`)

**Context1:** Eli lets go of a solid block less dense than water high in open air.

**Context2:** Eli lets go of a solid block less dense than water deep under a river.

**Target1:** The block does not rise upward.

**Target2:** The block does not fall downward.

Review: 15w / 15w; 6w / 6w. Matched negated-target twin of `BD20a`, holding contexts fixed with zero negation in contexts.
