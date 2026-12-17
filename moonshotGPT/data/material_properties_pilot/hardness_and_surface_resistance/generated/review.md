# Material properties: hardness_and_surface_resistance

Compiled release `material_properties_v0_1` containing **113 pairs** across **1 family**, **3 skills**, **12 sub-scenarios**, and **72 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `hardness_and_surface_resistance` | `scratch_hardness_and_antisymmetry` | 4 | 24 | 37 (24 + 13) | 33.33% |
| `hardness_and_surface_resistance` | `cutting_puncture_and_indentation_resistance` | 4 | 24 | 37 (24 + 13) | 33.33% |
| `hardness_and_surface_resistance` | `hardness_and_surface_dissociation` | 4 | 24 | 39 (24 + 15) | 33.33% |

## Family: `hardness_and_surface_resistance` (72 scenes, 113 pairs)

### HS01a (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `oak_peg_soft_wax_vs_glass` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tess draws an oak wood peg firmly across a slab of soft wax.

**Context2:** Tess draws an oak wood peg firmly across a slab of glass.

**Target1:** The peg carves a visible groove.

**Target2:** The peg leaves the face unmarred.

Review: 13w / 12w; 6w / 6w. Household scratch baseline using an oak wood peg against soft wax vs glass; parent for passive `HS01f`.

### HS01b (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `iron_bolt_plastic_vs_ceramic` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Ravi pushes an iron bolt tip firmly across a hard plastic lid.

**Context2:** Ravi pushes an iron bolt tip firmly across a ceramic lid.

**Target1:** The lid picks up a scratch.

**Target2:** The lid resists the metal tip.

Review: 12w / 11w; 6w / 6w. Workshop scratch contrast using an iron bolt tip against hard plastic vs ceramic; parent for `HS01g`.

### HS01c (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `brass_rod_plaster_vs_granite` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sonia slides a brass rod firmly along a dry plaster ledge.

**Context2:** Sonia slides a brass rod firmly along a granite ledge.

**Target1:** The rod gouges a pale line.

**Target2:** The rod glides off smoothly.

Review: 11w / 10w; 6w / 5w. Street ledge scratch contrast using a brass rod against dry plaster vs granite.

### HS01d (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `plastic_tab_chalk_vs_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Scraped by a hard plastic tab, the left block is chalk and the right block is concrete.

**Context2:** Scraped by a hard plastic tab, the right block is chalk and the left block is concrete.

**Target1:** The left block gets scarred.

**Target2:** The right block gets scarred.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting a hard plastic tab against chalk vs concrete; parent for `HS01e`.

### HS01e (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `plastic_tab_chalk_vs_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS01d` | parent=`HS01d`)

**Context1:** Scraped by a hard plastic tab, the right block is concrete and the left block is chalk.

**Context2:** Scraped by a hard plastic tab, the left block is concrete and the right block is chalk.

**Target1:** The left block gets scarred.

**Target2:** The right block gets scarred.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `HS01d`, preserving every word while naming concrete first.

### HS01f (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `oak_peg_soft_wax_vs_glass` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS01a` | parent=`HS01a`)

**Context1:** An oak wood peg is drawn firmly across a slab of soft wax by Tess.

**Context2:** An oak wood peg is drawn firmly across a slab of glass by Tess.

**Target1:** The peg carves a visible groove.

**Target2:** The peg leaves the face unmarred.

Review: 15w / 14w; 6w / 6w. Matched passive-voice twin of `HS01a` holding targets fixed.

### HS01g (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `iron_bolt_plastic_vs_ceramic` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS01b` | parent=`HS01b`)

**Context1:** Ravi pushes an iron bolt tip firmly across a hard plastic lid.

**Context2:** Ravi pushes an iron bolt tip firmly across a ceramic lid.

**Target1:** The lid gains a clear score.

**Target2:** The lid stays smooth and intact.

Review: 12w / 11w; 6w / 6w. Matched target-synonym twin of `HS01b` holding contexts fixed.

### HS01h (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `glass_shard_aluminum_vs_granite_rail` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Priya rakes a glass shard firmly across an aluminum bench rail.

**Context2:** Priya rakes a glass shard firmly across a granite bench rail.

**Target1:** The rail takes deep scratches.

**Target2:** The rail stays completely smooth.

Review: 11w / 11w; 5w / 5w. Non-metal glass shard scratch contrast against soft aluminum vs hard granite.

### HS01i (skill=`scratch_hardness_and_antisymmetry` | sub=`tool_scratching_soft_vs_hard_surfaces` | `brick_corner_oak_vs_ceramic_post` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Hugo works a brick corner firmly along an oak wood post.

**Context2:** Hugo works a brick corner firmly along a ceramic post.

**Target1:** The post gains a rough groove.

**Target2:** The post holds a slick finish.

Review: 11w / 10w; 6w / 6w. Masonry brick corner scratch contrast against oak wood vs hard ceramic.

### HS02a (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `ceramic_vs_aluminum_tiles_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Grinding edge to edge, the left tile is ceramic and the right tile is aluminum.

**Context2:** Grinding edge to edge, the right tile is ceramic and the left tile is aluminum.

**Target1:** The right tile takes a scratch.

**Target2:** The left tile takes a scratch.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) testing two-solid scratch antisymmetry between ceramic and aluminum; parent for `HS02e`.

### HS02b (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `granite_vs_copper_plate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Omar presses a granite corner firmly along a copper plate.

**Context2:** Omar presses a copper corner firmly along a granite plate.

**Target1:** The plate gets deeply scored.

**Target2:** The plate stays completely smooth.

Review: 10w / 10w; 5w / 5w. Exact word-bag swap (`granite` ↔ `copper`) testing tool-vs-plate hardness asymmetry; zero context negation, parent for `HS02f`.

### HS02c (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `glass_vs_hard_plastic_tray_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nora runs a glass rim firmly across a hard plastic tray.

**Context2:** Nora runs a hard plastic rim firmly across a glass tray.

**Target1:** The tray bears a fresh nick.

**Target2:** The tray holds a clean face.

Review: 11w / 11w; 6w / 6w. Exact word-bag swap (`glass` ↔ `hard plastic`) testing rim-vs-tray scratch antisymmetry.

### HS02d (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `sandstone_vs_brass_bars_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Rubbed corner to corner, the front bar is sandstone and the back bar is brass.

**Context2:** Rubbed corner to corner, the back bar is sandstone and the front bar is brass.

**Target1:** The back bar suffers a gouge.

**Target2:** The front bar suffers a gouge.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting harder sandstone against softer brass; parent for converse `HS02g`.

### HS02e (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `ceramic_vs_aluminum_tiles_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS02a` | parent=`HS02a`)

**Context1:** Pressing rim to rim, the left tile is ceramic and the right tile is aluminum.

**Context2:** Pressing rim to rim, the right tile is ceramic and the left tile is aluminum.

**Target1:** The right tile takes a scratch.

**Target2:** The left tile takes a scratch.

Review: 15w / 15w; 6w / 6w. Matched synonym-predicate twin of `HS02a` replacing `Grinding edge to edge` with `Pressing rim to rim`.

### HS02f (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `granite_vs_copper_plate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS02b` | parent=`HS02b`)

**Context1:** Omar presses a granite corner firmly along a copper plate.

**Context2:** Omar presses a copper corner firmly along a granite plate.

**Target1:** The plate does not stay smooth.

**Target2:** The plate does not get scored.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `HS02b` with zero negation words in either context.

### HS02g (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `sandstone_vs_brass_bars_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS02d` | parent=`HS02d`)

**Context1:** Rubbed corner to corner, the front bar is sandstone and the back bar is brass.

**Context2:** Rubbed corner to corner, the back bar is sandstone and the front bar is brass.

**Target1:** The front bar escapes unscathed.

**Target2:** The back bar escapes unscathed.

Review: 15w / 15w; 5w / 5w. Matched converse-polarity twin of `HS02d` querying which bar stays unscathed instead of gouged.

### HS02h (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `steel_vs_copper_strip_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nina files a steel corner firmly along a copper strip.

**Context2:** Nina files a copper corner firmly along a steel strip.

**Target1:** The strip catches a deep mark.

**Target2:** The strip keeps a clean face.

Review: 10w / 10w; 6w / 6w. Exact word-bag swap (`steel` ↔ `copper`) testing two-metal scratch antisymmetry.

### HS02i (skill=`scratch_hardness_and_antisymmetry` | sub=`antisymmetric_two_solid_scratching` | `ceramic_vs_brass_curb_marker_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A ceramic rim grinds firmly across a brass curb marker.

**Context2:** A brass rim grinds firmly across a ceramic curb marker.

**Target1:** The marker picks up a furrow.

**Target2:** The marker resists the edge completely.

Review: 10w / 10w; 6w / 6w. Exact word-bag swap (`ceramic` ↔ `brass`) testing ceramic vs brass scratch antisymmetry.

### HS03a (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `chalk_vs_granite_slate_board` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Marco traces a chunk of chalk firmly along a slate board.

**Context2:** Marco traces a chunk of granite firmly along a slate board.

**Target1:** The chunk wears into dust.

**Target2:** The chunk keeps its edge.

Review: 11w / 11w; 5w / 5w. Playground board baseline contrasting friable chalk wear vs hard granite; parent for `HS03e`.

### HS03b (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `soft_wax_vs_ceramic_rough_brick` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Farah drags a block of soft wax across a rough brick.

**Context2:** Farah drags a block of ceramic across a rough brick.

**Target1:** The block sheds a pale smear.

**Target2:** The block holds a sharp corner.

Review: 11w / 10w; 6w / 6w. Brick abrasion contrast between soft wax streaking vs hard ceramic; zero context negation, parent for `HS03f`.

### HS03c (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `charcoal_vs_steel_unglazed_clay` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Devon works a rod of charcoal across unglazed clay.

**Context2:** Devon works a rod of steel across unglazed clay.

**Target1:** The rod crumbles into a streak.

**Target2:** The rod preserves a full tip.

Review: 9w / 9w; 6w / 6w. Workshop wear contrast between charcoal vs steel on unglazed clay; parent for past-tense `HS03g`.

### HS03d (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `plaster_vs_granite_brick_step_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pulled across a rough brick step, the left block is dry plaster and the right block is granite.

**Context2:** Pulled across a rough brick step, the right block is dry plaster and the left block is granite.

**Target1:** The left block grinds down.

**Target2:** The right block grinds down.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting soft dry plaster wear vs hard granite; parent for converse `HS03h`.

### HS03e (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `chalk_vs_granite_slate_board` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS03a` | parent=`HS03a`)

**Context1:** Marco strokes a chunk of chalk firmly along a slate board.

**Context2:** Marco strokes a chunk of granite firmly along a slate board.

**Target1:** The chunk wears into dust.

**Target2:** The chunk keeps its edge.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `HS03a` replacing `traces` with `strokes`.

### HS03f (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `soft_wax_vs_ceramic_rough_brick` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:7/7 | control=`target_form` | target_form=`negated` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS03b` | parent=`HS03b`)

**Context1:** Farah drags a block of soft wax across a rough brick.

**Context2:** Farah drags a block of ceramic across a rough brick.

**Target1:** The block does not hold its corner.

**Target2:** The block does not shed a smear.

Review: 11w / 10w; 7w / 7w. Matched negated-target twin of `HS03b` with zero negation words in either context.

### HS03g (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `charcoal_vs_steel_unglazed_clay` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS03c` | parent=`HS03c`)

**Context1:** Devon worked a rod of charcoal across unglazed clay.

**Context2:** Devon worked a rod of steel across unglazed clay.

**Target1:** The rod crumbled into a streak.

**Target2:** The rod preserved a full tip.

Review: 9w / 9w; 6w / 6w. Matched past-tense twin of `HS03c`.

### HS03h (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `plaster_vs_granite_brick_step_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS03d` | parent=`HS03d`)

**Context1:** Pulled across a rough brick step, the left block is dry plaster and the right block is granite.

**Context2:** Pulled across a rough brick step, the right block is dry plaster and the left block is granite.

**Target1:** The right block stays whole.

**Target2:** The left block stays whole.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `HS03d` querying which block stays whole instead of grinding down.

### HS03i (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `soap_bar_vs_glass_slate_tray` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Jude draws a soap bar firmly across a rough slate tray.

**Context2:** Jude draws a glass bar firmly across a rough slate tray.

**Target1:** The bar leaves a cloudy smear.

**Target2:** The bar stays firm and intact.

Review: 11w / 11w; 6w / 6w. Household wear contrast between soft soap bar streaking vs hard glass on slate.

### HS03j (skill=`scratch_hardness_and_antisymmetry` | sub=`soft_wear_and_streaking_on_hard_surfaces` | `charcoal_vs_granite_brick_curb` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Toby slides a piece of charcoal hard along a brick curb.

**Context2:** Toby slides a piece of granite hard along a brick curb.

**Target1:** The piece streaks the rough curb.

**Target2:** The piece protects its sharp tip.

Review: 11w / 11w; 6w / 6w. Curb abrasion contrast between friable charcoal vs hard granite on brick.

### HS04a (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `brass_rim_plaster_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After a brass rim slides firmly across a block, a deep groove marks the face.

**Context2:** After a brass rim slides firmly across a block, the face remains smooth and bare.

**Target1:** The block consists of dry plaster.

**Target2:** The block consists of granite.

Review: 15w / 15w; 6w / 5w. Reverse material diagnosis from brass-rim scratch mark vs smooth face; parent for `HS04f`.

### HS04b (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `fingernail_soap_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** When a fingernail digs firmly along a bar, a shallow furrow forms immediately.

**Context2:** When a fingernail digs firmly along a bar, the smooth face stays untouched.

**Target1:** The bar is a soap bar.

**Target2:** The bar is a ceramic bar.

Review: 13w / 13w; 6w / 6w. Reverse fingernail Mohs diagnosis contrasting soap bar vs ceramic bar; parent for past-tense `HS04g`.

### HS04c (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `rod_brick_wear_relative_hardness_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`mixed`)

**Context1:** Driven firmly along a rough brick, a rod grinds down and leaves dust.

**Context2:** Driven firmly along a rough brick, a rod keeps its sharp intact tip.

**Target1:** The rod is softer than brick.

**Target2:** The rod is harder than brick.

Review: 13w / 13w; 6w / 6w. Mixed-evidence reverse diagnosis inferring an unnamed rod's hardness relative to brick from abrasive wear.

### HS04d (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `bars_edge_notch_hardness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`anonymous_substance`)

**Context1:** Ground edge to edge, the front bar stays smooth while the back bar takes a notch.

**Context2:** Ground edge to edge, the back bar stays smooth while the front bar takes a notch.

**Target1:** The front bar is harder.

**Target2:** The back bar is harder.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse hardness diagnosis; parent for `HS04e`.

### HS04e (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `bars_edge_notch_hardness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`anonymous_substance` | matched=`HS04d` | parent=`HS04d`)

**Context1:** Ground edge to edge, the back bar takes a notch while the front bar stays smooth.

**Context2:** Ground edge to edge, the front bar takes a notch while the back bar stays smooth.

**Target1:** The front bar is harder.

**Target2:** The back bar is harder.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `HS04d`, preserving every word while naming the notched bar first.

### HS04f (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `brass_rim_plaster_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS04a` | parent=`HS04a`)

**Context1:** After a brass rim slides firmly across a block, a deep groove marks the face.

**Context2:** After a brass rim slides firmly across a block, the face remains smooth and bare.

**Target1:** Dry plaster forms the block.

**Target2:** Granite forms the block.

Review: 15w / 15w; 5w / 4w. Matched target-synonym twin of `HS04a` holding contexts fixed.

### HS04g (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `fingernail_soap_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS04b` | parent=`HS04b`)

**Context1:** When a fingernail dug firmly along a bar, a shallow furrow formed immediately.

**Context2:** When a fingernail dug firmly along a bar, the smooth face stayed untouched.

**Target1:** The bar was a soap bar.

**Target2:** The bar was a ceramic bar.

Review: 13w / 13w; 6w / 6w. Matched past-tense twin of `HS04b`.

### HS04h (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `iron_bolt_copper_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Raked firmly by an iron bolt, a plaque takes a deep bright scratch.

**Context2:** Raked firmly by an iron bolt, a plaque stays smooth with zero marks.

**Target1:** Copper forms the plaque.

**Target2:** Ceramic forms the plaque.

Review: 13w / 13w; 4w / 4w. Reverse scratch diagnosis contrasting softer copper vs harder ceramic plaque.

### HS04i (skill=`scratch_hardness_and_antisymmetry` | sub=`reverse_scratch_hardness_diagnosis` | `brass_buckle_oak_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** After a brass buckle slides hard along a rail, a clear gouge appears.

**Context2:** After a brass buckle slides hard along a rail, the surface stays untouched.

**Target1:** The rail uses oak wood.

**Target2:** The rail uses granite.

Review: 13w / 13w; 5w / 4w. Reverse rail diagnosis contrasting oak wood vs granite under a brass buckle.

### HS05a (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `table_knife_butter_vs_ceramic` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Lina pushes a table knife straight down onto a block of cold butter.

**Context2:** Lina pushes a table knife straight down onto a block of ceramic.

**Target1:** The blade slices deep inside.

**Target2:** The blade stops at the top.

Review: 13w / 12w; 5w / 6w. Household knife-slicing baseline contrasting cold butter vs ceramic; parent for passive `HS05f`.

### HS05b (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `utility_knife_cardboard_vs_steel` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Eli pulls a utility knife firmly across a panel of cardboard.

**Context2:** Eli pulls a utility knife firmly across a panel of steel.

**Target1:** The blade parts the panel.

**Target2:** The blade rides over the surface.

Review: 11w / 11w; 5w / 6w. Workshop utility-knife contrast between cardboard vs steel panel; parent for `HS05g`.

### HS05c (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `scissors_felt_vs_slate_square` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Hana closes ordinary scissors around a square of felt.

**Context2:** Hana closes ordinary scissors around a square of slate.

**Target1:** The scissors sever the square.

**Target2:** The scissors jam against the edge.

Review: 9w / 9w; 5w / 6w. Scissors shearing contrast between felt vs slate square with zero metal-foil edge case.

### HS05d (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `pocketknife_wax_vs_granite_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Beneath a firm pocketknife blade, the left lump is soft wax and the right lump is granite.

**Context2:** Beneath a firm pocketknife blade, the right lump is soft wax and the left lump is granite.

**Target1:** The left lump splits open.

**Target2:** The right lump splits open.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting pocketknife slicing on soft wax vs granite; parent for `HS05e`.

### HS05e (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `pocketknife_wax_vs_granite_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS05d` | parent=`HS05d`)

**Context1:** Beneath a firm pocketknife blade, the right lump is granite and the left lump is soft wax.

**Context2:** Beneath a firm pocketknife blade, the left lump is granite and the right lump is soft wax.

**Target1:** The left lump splits open.

**Target2:** The right lump splits open.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `HS05d`, preserving every word while naming granite first.

### HS05f (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `table_knife_butter_vs_ceramic` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:5/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS05a` | parent=`HS05a`)

**Context1:** A table knife is pushed straight down onto a block of cold butter by Lina.

**Context2:** A table knife is pushed straight down onto a block of ceramic by Lina.

**Target1:** The blade slices deep inside.

**Target2:** The blade stops at the top.

Review: 15w / 14w; 5w / 6w. Matched passive-voice twin of `HS05a` holding targets fixed.

### HS05g (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `utility_knife_cardboard_vs_steel` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS05b` | parent=`HS05b`)

**Context1:** Eli pulls a utility knife firmly across a panel of cardboard.

**Context2:** Eli pulls a utility knife firmly across a panel of steel.

**Target1:** The blade cuts through the panel.

**Target2:** The blade slides over the surface.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `HS05b` holding contexts fixed.

### HS05h (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `paring_knife_soap_vs_glass_bar` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mila draws a paring knife straight down into a soap bar.

**Context2:** Mila draws a paring knife straight down into a glass bar.

**Target1:** The knife shaves off a curl.

**Target2:** The knife halts against the top.

Review: 11w / 11w; 6w / 6w. Paring-knife slicing contrast between a soap bar vs hard glass bar.

### HS05i (skill=`cutting_puncture_and_indentation_resistance` | sub=`slicing_and_shearing_with_blades` | `shears_vinyl_tarp_vs_brass_strap` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ian squeezes kitchen shears across a strap of vinyl tarp.

**Context2:** Ian squeezes kitchen shears across a strap of brass.

**Target1:** The blades clip through the strap.

**Target2:** The blades stall against the strap.

Review: 10w / 9w; 6w / 6w. Kitchen-shears contrast between cuttable vinyl tarp vs tough brass strap.

### HS06a (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `thumbtack_clay_vs_glass` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mina sticks a thumbtack point straight into a slab of modeling clay.

**Context2:** Mina sticks a thumbtack point straight into a slab of glass.

**Target1:** The pin sinks into the slab.

**Target2:** The pin halts against the face.

Review: 12w / 11w; 6w / 6w. Thumbtack puncture baseline contrasting modeling clay vs glass; parent for `HS06e`.

### HS06b (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `needle_sponge_vs_steel_pad` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sam jabs a sewing needle down against a thick pad of foam sponge.

**Context2:** Sam jabs a sewing needle down against a thick pad of steel.

**Target1:** The needle pokes straight through.

**Target2:** The needle stalls on the surface.

Review: 13w / 12w; 5w / 6w. Matched-thickness needle puncture contrast between foam sponge vs steel; zero context negation, parent for `HS06f`.

### HS06c (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `fork_tine_putty_vs_slate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen stabs a fork tine firmly onto a block of putty.

**Context2:** Owen stabs a fork tine firmly onto a block of slate.

**Target1:** The tine buries into the block.

**Target2:** The tine stops at the face.

Review: 11w / 11w; 6w / 6w. Point-penetration contrast using a fork tine against putty vs slate.

### HS06d (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `nail_cardboard_vs_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:7/7 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pushed by a sharp nail, the left board is cardboard and the right board is concrete.

**Context2:** Pushed by a sharp nail, the right board is cardboard and the left board is concrete.

**Target1:** The left board lets the nail enter.

**Target2:** The right board lets the nail enter.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting puncture resistance of cardboard vs concrete; parent for converse `HS06g`.

### HS06e (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `thumbtack_clay_vs_glass` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS06a` | parent=`HS06a`)

**Context1:** Mina drives a thumbtack point straight into a slab of modeling clay.

**Context2:** Mina drives a thumbtack point straight into a slab of glass.

**Target1:** The pin sinks into the slab.

**Target2:** The pin halts against the face.

Review: 12w / 11w; 6w / 6w. Matched synonym-predicate twin of `HS06a` replacing `sticks` with `drives`.

### HS06f (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `needle_sponge_vs_steel_pad` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS06b` | parent=`HS06b`)

**Context1:** Sam jabs a sewing needle down against a thick pad of foam sponge.

**Context2:** Sam jabs a sewing needle down against a thick pad of steel.

**Target1:** The needle does not stall outside.

**Target2:** The needle does not poke through.

Review: 13w / 12w; 6w / 6w. Matched negated-target twin of `HS06b` with zero negation words in either context.

### HS06g (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `nail_cardboard_vs_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS06d` | parent=`HS06d`)

**Context1:** Pushed by a sharp nail, the left board is cardboard and the right board is concrete.

**Context2:** Pushed by a sharp nail, the right board is cardboard and the left board is concrete.

**Target1:** The right board blocks the nail.

**Target2:** The left board blocks the nail.

Review: 16w / 16w; 6w / 6w. Matched converse-polarity twin of `HS06d` querying which board blocks the nail.

### HS06h (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `skewer_cold_butter_vs_ceramic_block` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Rosa drives a wooden skewer straight down onto a block of cold butter.

**Context2:** Rosa drives a wooden skewer straight down onto a block of ceramic.

**Target1:** The skewer slides deep inside.

**Target2:** The skewer stays outside the block.

Review: 13w / 12w; 5w / 6w. Household skewer puncture contrast between cold butter vs hard ceramic.

### HS06i (skill=`cutting_puncture_and_indentation_resistance` | sub=`puncturing_and_piercing_with_points` | `steel_awl_burlap_vs_granite_square` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Evan sticks a steel awl straight down onto a square of burlap.

**Context2:** Evan sticks a steel awl straight down onto a square of granite.

**Target1:** The point pierces the square.

**Target2:** The point rests against the top.

Review: 12w / 12w; 5w / 6w. Steel-awl puncture contrast between penetrable burlap vs hard granite.

### HS07a (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `brass_stamp_putty_vs_granite` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kira presses a brass stamp hard onto a smooth slab of putty.

**Context2:** Kira presses a brass stamp hard onto a smooth slab of granite.

**Target1:** The slab dents under the stamp.

**Target2:** The slab stays smooth and undented.

Review: 12w / 12w; 6w / 6w. Workshop indentation baseline contrasting brass stamp on putty vs granite; parent for `HS07e`.

### HS07b (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `thumb_clay_vs_glass_disc` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo leans his thumb hard against a smooth disc of modeling clay.

**Context2:** Leo leans his thumb hard against a smooth disc of glass.

**Target1:** The disc holds a deep hollow.

**Target2:** The disc resists the thumb completely.

Review: 12w / 11w; 6w / 6w. Thumb-imprint contrast between modeling clay vs glass; zero context negation, parent for `HS07f`.

### HS07c (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `bolt_head_soap_vs_granite_bar` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Vera forces a steel bolt head hard onto a soap bar.

**Context2:** Vera forces a steel bolt head hard onto a granite bar.

**Target1:** The bar gains a sunken print.

**Target2:** The bar keeps a smooth face.

Review: 11w / 11w; 6w / 6w. Indentation contrast using a steel bolt head on a soap bar vs granite bar; parent for past-tense `HS07g`.

### HS07d (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `heavy_coin_wax_vs_iron_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stamped by a heavy coin, the left cube is soft wax and the right cube is iron.

**Context2:** Stamped by a heavy coin, the right cube is soft wax and the left cube is iron.

**Target1:** The left cube shows a rim pit.

**Target2:** The right cube shows a rim pit.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting coin indentation on soft wax vs iron; parent for converse `HS07h`.

### HS07e (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `brass_stamp_putty_vs_granite` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS07a` | parent=`HS07a`)

**Context1:** Kira pushes a brass stamp hard onto a smooth slab of putty.

**Context2:** Kira pushes a brass stamp hard onto a smooth slab of granite.

**Target1:** The slab dents under the stamp.

**Target2:** The slab stays smooth and undented.

Review: 12w / 12w; 6w / 6w. Matched synonym-predicate twin of `HS07a` replacing `presses` with `pushes`.

### HS07f (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `thumb_clay_vs_glass_disc` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/7 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS07b` | parent=`HS07b`)

**Context1:** Leo leans his thumb hard against a smooth disc of modeling clay.

**Context2:** Leo leans his thumb hard against a smooth disc of glass.

**Target1:** The disc does not stay level.

**Target2:** The disc does not take a hollow.

Review: 12w / 11w; 6w / 7w. Matched negated-target twin of `HS07b` with zero negation words in either context.

### HS07g (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `bolt_head_soap_vs_granite_bar` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS07c` | parent=`HS07c`)

**Context1:** Vera forced a steel bolt head hard onto a soap bar.

**Context2:** Vera forced a steel bolt head hard onto a granite bar.

**Target1:** The bar gained a sunken print.

**Target2:** The bar kept a smooth face.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `HS07c`.

### HS07h (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `heavy_coin_wax_vs_iron_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS07d` | parent=`HS07d`)

**Context1:** Stamped by a heavy coin, the left cube is soft wax and the right cube is iron.

**Context2:** Stamped by a heavy coin, the right cube is soft wax and the left cube is iron.

**Target1:** The right cube remains unblemished.

**Target2:** The left cube remains unblemished.

Review: 17w / 17w; 5w / 5w. Matched converse-polarity twin of `HS07d` querying which cube remains unblemished.

### HS07i (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `wood_peg_butter_vs_slate_slab` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ava leans a wooden peg hard onto a slab of cold butter.

**Context2:** Ava leans a wooden peg hard onto a slab of slate.

**Target1:** The peg sinks a round pit.

**Target2:** The peg leaves the face unmarred.

Review: 12w / 11w; 6w / 6w. Blunt-peg indentation contrast between cold butter vs rigid slate.

### HS07j (skill=`cutting_puncture_and_indentation_resistance` | sub=`surface_indentation_and_imprinting` | `iron_nut_putty_vs_brick_block` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noah clamps an iron nut hard onto a smooth block of putty.

**Context2:** Noah clamps an iron nut hard onto a smooth block of brick.

**Target1:** The nut stamps a sharp ring.

**Target2:** The block preserves a smooth top.

Review: 12w / 12w; 6w / 6w. Workshop clamp-indentation contrast between yielding putty vs hard brick.

### HS08a (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `utility_knife_cardboard_vs_steel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pulled firmly across a panel, a utility knife cuts right through on one pass.

**Context2:** Pulled firmly across a panel, a utility knife stops short along the hard face.

**Target1:** The panel consists of cardboard.

**Target2:** The panel consists of steel.

Review: 14w / 14w; 5w / 5w. Reverse material diagnosis from utility-knife cutting vs halting; parent for `HS08f`.

### HS08b (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `table_knife_butter_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** When a table knife pushes down onto a block, the edge sinks deep inside.

**Context2:** When a table knife pushes down onto a block, the edge halts on top.

**Target1:** The block is cold butter.

**Target2:** The block is ceramic.

Review: 14w / 14w; 5w / 4w. Reverse household diagnosis from table-knife penetration vs stopping; parent for past-tense `HS08g`.

### HS08c (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `boot_heel_indentation_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/14, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Stepped on hard by a boot heel, a slab keeps a sunken pit on its face.

**Context2:** Stepped on hard by a boot heel, a slab stays completely level and unmarked.

**Target1:** The slab yields to pressure.

**Target2:** The slab resists indentation.

Review: 16w / 14w; 5w / 4w. Anonymous-substance reverse diagnosis inferring indentation resistance from boot-heel imprint vs unmarked face.

### HS08d (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `thumbtack_pads_softness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Poked by a thumbtack, the front pad takes a hole while the back pad stays intact.

**Context2:** Poked by a thumbtack, the back pad takes a hole while the front pad stays intact.

**Target1:** The front pad is softer.

**Target2:** The back pad is softer.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) anonymous reverse puncture diagnosis; parent for `HS08e`.

### HS08e (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `thumbtack_pads_softness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`HS08d` | parent=`HS08d`)

**Context1:** Poked by a thumbtack, the back pad stays intact while the front pad takes a hole.

**Context2:** Poked by a thumbtack, the front pad stays intact while the back pad takes a hole.

**Target1:** The front pad is softer.

**Target2:** The back pad is softer.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `HS08d`, preserving every word while naming the intact pad first.

### HS08f (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `utility_knife_cardboard_vs_steel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS08a` | parent=`HS08a`)

**Context1:** Pulled firmly across a panel, a utility knife cuts right through on one pass.

**Context2:** Pulled firmly across a panel, a utility knife stops short along the hard face.

**Target1:** Cardboard forms the panel.

**Target2:** Steel forms the panel.

Review: 14w / 14w; 4w / 4w. Matched target-synonym twin of `HS08a` holding contexts fixed.

### HS08g (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `table_knife_butter_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/4 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS08b` | parent=`HS08b`)

**Context1:** When a table knife pushed down onto a block, the edge sank deep inside.

**Context2:** When a table knife pushed down onto a block, the edge halted on top.

**Target1:** The block was cold butter.

**Target2:** The block was ceramic.

Review: 14w / 14w; 5w / 4w. Matched past-tense twin of `HS08b`.

### HS08h (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `paring_knife_wax_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Drawn straight across a lump, a paring knife carves a thick ribbon off.

**Context2:** Drawn straight across a lump, a paring knife stops dead on the edge.

**Target1:** Soft wax forms the lump.

**Target2:** Granite forms the lump.

Review: 13w / 13w; 5w / 4w. Reverse carving diagnosis contrasting soft wax vs hard granite.

### HS08i (skill=`cutting_puncture_and_indentation_resistance` | sub=`reverse_cutting_and_indentation_diagnosis` | `needle_sponge_vs_steel_pad_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Jabbed by a sewing needle, a thick pad lets the point pass straight through.

**Context2:** Jabbed by a sewing needle, a thick pad stops the point right outside.

**Target1:** The pad uses foam sponge.

**Target2:** The pad uses steel.

Review: 14w / 13w; 5w / 4w. Reverse puncture diagnosis contrasting penetrable foam sponge vs solid steel.

### HS09a (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `scratch_metal_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`HS09` | row_factor=`aligned` | column_factor=`correct_first` | matched=`HS09b`)

**Context1:** Worked edge to edge, the left tile is oak wood and the right tile is steel.

**Context2:** Worked edge to edge, the right tile is oak wood and the left tile is steel.

**Target1:** The left tile gets scratched.

**Target2:** The right tile gets scratched.

Review: 16w / 16w; 5w / 5w. Grid `HS09` aligned cell (metal steel beats nonmetal oak wood), correct entity first; parent for `HS09e`.

### HS09b (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `scratch_metal_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`HS09` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`HS09a`)

**Context1:** Worked edge to edge, the left tile is aluminum and the right tile is ceramic.

**Context2:** Worked edge to edge, the right tile is aluminum and the left tile is ceramic.

**Target1:** The left tile gets scratched.

**Target2:** The right tile gets scratched.

Review: 15w / 15w; 5w / 5w. Grid `HS09` conflicting cell (nonmetal ceramic beats metal aluminum), correct entity first; parent for `HS09f`.

### HS09c (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `glass_rim_copper_vs_granite_coaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Ada slides a glass mug rim firmly across a copper coaster.

**Context2:** Ada slides a glass mug rim firmly across a granite coaster.

**Target1:** The coaster acquires deep grooves.

**Target2:** The coaster stays completely smooth.

Review: 11w / 11w; 5w / 5w. Household conflicting dissociation where nonmetal glass scratches metal copper while granite resists; parent for passive `HS09g`.

### HS09d (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `granite_pebble_brass_vs_ceramic_mug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Ben scrapes a granite pebble firmly along a brass camp mug.

**Context2:** Ben scrapes a granite pebble firmly along a ceramic camp mug.

**Target1:** The mug suffers a clear score.

**Target2:** The mug holds a smooth finish.

Review: 11w / 11w; 6w / 6w. Camp-mug conflicting dissociation where granite scratches brass while ceramic resists; parent for `HS09h`.

### HS09e (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `scratch_metal_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`HS09` | row_factor=`aligned` | column_factor=`correct_second` | matched=`HS09a` | parent=`HS09a`)

**Context1:** Worked edge to edge, the right tile is steel and the left tile is oak wood.

**Context2:** Worked edge to edge, the left tile is steel and the right tile is oak wood.

**Target1:** The left tile gets scratched.

**Target2:** The right tile gets scratched.

Review: 16w / 16w; 5w / 5w. Grid `HS09` aligned mention-order twin of `HS09a`, preserving every word while naming oak wood second.

### HS09f (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `scratch_metal_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`HS09` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`HS09b` | parent=`HS09b`)

**Context1:** Worked edge to edge, the right tile is ceramic and the left tile is aluminum.

**Context2:** Worked edge to edge, the left tile is ceramic and the right tile is aluminum.

**Target1:** The left tile gets scratched.

**Target2:** The right tile gets scratched.

Review: 15w / 15w; 5w / 5w. Grid `HS09` conflicting mention-order twin of `HS09b`, preserving every word while naming aluminum second.

### HS09g (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `glass_rim_copper_vs_granite_coaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS09c` | parent=`HS09c`)

**Context1:** A glass mug rim is slid firmly across a copper coaster by Ada.

**Context2:** A glass mug rim is slid firmly across a granite coaster by Ada.

**Target1:** The coaster acquires deep grooves.

**Target2:** The coaster stays completely smooth.

Review: 13w / 13w; 5w / 5w. Matched passive-voice twin of `HS09c` holding targets fixed.

### HS09h (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `granite_pebble_brass_vs_ceramic_mug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS09d` | parent=`HS09d`)

**Context1:** Ben drags a granite pebble firmly along a brass camp mug.

**Context2:** Ben drags a granite pebble firmly along a ceramic camp mug.

**Target1:** The mug suffers a clear score.

**Target2:** The mug holds a smooth finish.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `HS09d` replacing `scrapes` with `drags`.

### HS09i (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `glass_corner_aluminum_vs_granite_rail` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Clara slides a glass corner firmly along an aluminum rail.

**Context2:** Clara slides a glass corner firmly along a granite rail.

**Target1:** The rail picks up a score.

**Target2:** The rail resists the glass edge.

Review: 10w / 10w; 6w / 6w. Conflicting dissociation where nonmetal glass scratches metal aluminum while granite resists.

### HS09j (skill=`hardness_and_surface_dissociation` | sub=`metal_cue_vs_hard_nonmetal` | `sandstone_corner_iron_vs_granite_sign` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A sandstone corner grinds firmly across an iron trail sign.

**Context2:** A sandstone corner grinds firmly across a granite trail sign.

**Target1:** The sign gains a bright furrow.

**Target2:** The sign keeps a smooth face.

Review: 10w / 10w; 6w / 6w. Trail-sign dissociation where hard sandstone scratches iron while granite stays smooth.

### HS10a (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `brass_fork_breakable_glass_vs_plastic_dish` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Zoe rakes a brass fork tine firmly across a breakable glass dish.

**Context2:** Zoe rakes a brass fork tine firmly across an unbreakable hard plastic dish.

**Target1:** The dish resists the metal tine.

**Target2:** The dish takes a clear scratch.

Review: 12w / 13w; 6w / 6w. Kitchen dish dissociation contrasting scratch-resistant breakable glass vs soft unbreakable hard plastic; parent for `HS10e`.

### HS10b (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `utility_knife_brittle_ceramic_vs_leather_coaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Caleb works a utility knife firmly across a brittle ceramic coaster.

**Context2:** Caleb works a utility knife firmly across a tough leather coaster.

**Target1:** The blade stalls along the top.

**Target2:** The blade cuts into the coaster.

Review: 11w / 11w; 6w / 6w. Coaster dissociation contrasting cut-resistant brittle ceramic vs cuttable tough leather; zero context negation, parent for `HS10f`.

### HS10c (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `brass_key_fragile_glass_vs_rubber_lid` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A brass key grinds firmly against a fragile glass lid.

**Context2:** A brass key grinds firmly against a tough rubber lid.

**Target1:** The lid keeps a smooth face.

**Target2:** The lid bears a scuff mark.

Review: 10w / 10w; 6w / 6w. Lid dissociation contrasting fragile glass resisting a brass key vs tough rubber scuffing; parent for past-tense `HS10h`.

### HS10d (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `iron_nail_brittle_ceramic_vs_aluminum_tag_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Under a dragging iron nail, the left tag is brittle ceramic and the right tag is tough aluminum.

**Context2:** Under a dragging iron nail, the right tag is brittle ceramic and the left tag is tough aluminum.

**Target1:** The right tag gains a furrow.

**Target2:** The left tag gains a furrow.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting brittle ceramic vs tough aluminum tags; parent for converse `HS10g`.

### HS10e (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `brass_fork_breakable_glass_vs_plastic_dish` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS10a` | parent=`HS10a`)

**Context1:** Zoe rakes a brass fork tine firmly across a breakable glass dish.

**Context2:** Zoe rakes a brass fork tine firmly across an unbreakable hard plastic dish.

**Target1:** The dish stays smooth and unmarked.

**Target2:** The dish picks up a groove.

Review: 12w / 13w; 6w / 6w. Matched target-synonym twin of `HS10a` holding contexts fixed.

### HS10f (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `utility_knife_brittle_ceramic_vs_leather_coaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS10b` | parent=`HS10b`)

**Context1:** Caleb works a utility knife firmly across a brittle ceramic coaster.

**Context2:** Caleb works a utility knife firmly across a tough leather coaster.

**Target1:** The blade does not cut inside.

**Target2:** The blade does not stall outside.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `HS10b` with zero negation words in either context.

### HS10g (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `iron_nail_brittle_ceramic_vs_aluminum_tag_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS10d` | parent=`HS10d`)

**Context1:** Under a dragging iron nail, the left tag is brittle ceramic and the right tag is tough aluminum.

**Context2:** Under a dragging iron nail, the right tag is brittle ceramic and the left tag is tough aluminum.

**Target1:** The left tag escapes any scratch.

**Target2:** The right tag escapes any scratch.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `HS10d` querying which tag escapes scratching.

### HS10h (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `brass_key_fragile_glass_vs_rubber_lid` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS10c` | parent=`HS10c`)

**Context1:** A brass key ground firmly against a fragile glass lid.

**Context2:** A brass key ground firmly against a tough rubber lid.

**Target1:** The lid kept a smooth face.

**Target2:** The lid bore a scuff mark.

Review: 10w / 10w; 6w / 6w. Matched past-tense twin of `HS10c`.

### HS10i (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `pocketknife_brittle_glass_vs_tough_rubber` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Felix draws a pocketknife firmly across a brittle glass block.

**Context2:** Felix draws a pocketknife firmly across a tough rubber block.

**Target1:** The blade glides off the face.

**Target2:** The blade slices into the block.

Review: 10w / 10w; 6w / 6w. Dissociation contrasting cut-resistant brittle glass vs cuttable tough rubber.

### HS10j (skill=`hardness_and_surface_dissociation` | sub=`hard_to_scratch_vs_brittle_to_impact` | `iron_bolt_fragile_ceramic_vs_tough_oak` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** An iron bolt rakes hard along a fragile ceramic post.

**Context2:** An iron bolt rakes hard along a tough oak wood post.

**Target1:** The post stays clean and smooth.

**Target2:** The post picks up deep grooves.

Review: 10w / 11w; 6w / 6w. Dissociation contrasting scratch-resistant fragile ceramic vs scratchable tough oak wood.

### HS11a (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `iron_file_heavy_copper_vs_ceramic_weight` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Maya files an iron edge firmly across a heavy copper weight.

**Context2:** Maya files an iron edge firmly across a lighter ceramic weight.

**Target1:** The weight takes bright grooves.

**Target2:** The weight stays smooth and unmarred.

Review: 11w / 11w; 5w / 6w. Workshop weight dissociation contrasting heavy soft copper vs lighter hard ceramic; parent for `HS11e`.

### HS11b (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `brass_buckle_rigid_plaster_vs_granite_wall` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tariq rakes a brass buckle firmly along a rigid dry plaster wall.

**Context2:** Tariq rakes a brass buckle firmly along a rigid granite wall.

**Target1:** The buckle carves a dusty line.

**Target2:** The buckle glides off unmarked.

Review: 12w / 11w; 6w / 5w. Wall dissociation contrasting rigid soft dry plaster vs rigid granite; zero context negation, parent for `HS11f`.

### HS11c (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `steel_cleat_stiff_oak_vs_granite_bench` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A steel cleat grinds across a stiff oak wood bench.

**Context2:** A steel cleat grinds across a stiff granite bench.

**Target1:** The bench picks up a gouge.

**Target2:** The bench holds a clean face.

Review: 10w / 9w; 6w / 6w. Park bench dissociation contrasting stiff scratchable oak wood vs stiff granite; parent for past-tense `HS11g`.

### HS11d (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `iron_chisel_stiff_chalk_vs_granite_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Met by an iron chisel, the front chunk is stiff chalk and the back chunk is granite.

**Context2:** Met by an iron chisel, the back chunk is stiff chalk and the front chunk is granite.

**Target1:** The front chunk yields under the blade.

**Target2:** The back chunk yields under the blade.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`front` ↔ `back`) contrasting stiff soft chalk vs granite under a chisel.

### HS11e (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `iron_file_heavy_copper_vs_ceramic_weight` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS11a` | parent=`HS11a`)

**Context1:** Maya draws an iron edge firmly across a heavy copper weight.

**Context2:** Maya draws an iron edge firmly across a lighter ceramic weight.

**Target1:** The weight takes bright grooves.

**Target2:** The weight stays smooth and unmarred.

Review: 11w / 11w; 5w / 6w. Matched synonym-predicate twin of `HS11a` replacing `files` with `draws`.

### HS11f (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `brass_buckle_rigid_plaster_vs_granite_wall` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:7/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS11b` | parent=`HS11b`)

**Context1:** Tariq rakes a brass buckle firmly along a rigid dry plaster wall.

**Context2:** Tariq rakes a brass buckle firmly along a rigid granite wall.

**Target1:** The buckle does not glide off unmarked.

**Target2:** The buckle does not carve a line.

Review: 12w / 11w; 7w / 7w. Matched negated-target twin of `HS11b` with zero negation words in either context.

### HS11g (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `steel_cleat_stiff_oak_vs_granite_bench` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`HS11c` | parent=`HS11c`)

**Context1:** A steel cleat ground across a stiff oak wood bench.

**Context2:** A steel cleat ground across a stiff granite bench.

**Target1:** The bench picked up a gouge.

**Target2:** The bench held a clean face.

Review: 10w / 9w; 6w / 6w. Matched past-tense twin of `HS11c`.

### HS11h (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `iron_nail_heavy_brass_vs_light_glass_tray` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Ivy pulls an iron nail firmly across a heavy brass tray.

**Context2:** Ivy pulls an iron nail firmly across a lighter glass tray.

**Target1:** The tray suffers a bright score.

**Target2:** The tray resists the sharp point.

Review: 11w / 11w; 6w / 6w. Weight-vs-hardness dissociation contrasting heavy soft brass vs lighter hard glass.

### HS11i (skill=`hardness_and_surface_dissociation` | sub=`heavy_or_rigid_vs_surface_softness` | `copper_coin_stiff_charcoal_vs_glass_slab` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A copper coin slides firmly across a stiff slab of charcoal.

**Context2:** A copper coin slides firmly across a stiff slab of glass.

**Target1:** The slab gains a pale furrow.

**Target2:** The slab keeps a clean face.

Review: 11w / 11w; 6w / 6w. Rigidity-vs-hardness dissociation contrasting stiff soft charcoal vs stiff hard glass.

### HS12a (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `puncture_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`HS12` | row_factor=`aligned` | column_factor=`correct_first` | matched=`HS12b`)

**Context1:** Jabbed with a thumbtack, the left slab is thin modeling clay and the right slab is thick glass.

**Context2:** Jabbed with a thumbtack, the right slab is thin modeling clay and the left slab is thick glass.

**Target1:** The left slab admits the pin.

**Target2:** The right slab admits the pin.

Review: 18w / 18w; 6w / 6w. Grid `HS12` aligned cell (`thin` aligns with puncturing, `thick` with blocking), correct entity first; parent for `HS12e`.

### HS12b (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `puncture_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`HS12` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`HS12a`)

**Context1:** Jabbed with a thumbtack, the left slab is thick modeling clay and the right slab is thin glass.

**Context2:** Jabbed with a thumbtack, the right slab is thick modeling clay and the left slab is thin glass.

**Target1:** The left slab admits the pin.

**Target2:** The right slab admits the pin.

Review: 18w / 18w; 6w / 6w. Grid `HS12` conflicting cell (`thick` conflicts with puncturing, `thin` with blocking), correct entity first; parent for `HS12f`.

### HS12c (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `knife_chop_thick_butter_vs_thin_ceramic` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Jonah chops a kitchen knife down onto a thick layer of cold butter.

**Context2:** Jonah chops a kitchen knife down onto a thin layer of ceramic.

**Target1:** The knife slices straight down.

**Target2:** The knife stops at the face.

Review: 13w / 12w; 5w / 6w. Kitchen chopping dissociation contrasting thick cold butter vs thin ceramic; parent for `HS12g`.

### HS12d (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `skewer_thick_putty_vs_thin_slate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stabbed with a wooden skewer, the front pad is thick putty and the back pad is thin slate.

**Context2:** Stabbed with a wooden skewer, the back pad is thick putty and the front pad is thin slate.

**Target1:** The front pad takes the skewer.

**Target2:** The back pad takes the skewer.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`front` ↔ `back`) contrasting thick putty vs thin slate; parent for converse `HS12h`.

### HS12e (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `puncture_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`HS12` | row_factor=`aligned` | column_factor=`correct_second` | matched=`HS12a` | parent=`HS12a`)

**Context1:** Jabbed with a thumbtack, the right slab is thick glass and the left slab is thin modeling clay.

**Context2:** Jabbed with a thumbtack, the left slab is thick glass and the right slab is thin modeling clay.

**Target1:** The left slab admits the pin.

**Target2:** The right slab admits the pin.

Review: 18w / 18w; 6w / 6w. Grid `HS12` aligned mention-order twin of `HS12a`, preserving every word while naming thin modeling clay second.

### HS12f (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `puncture_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`HS12` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`HS12b` | parent=`HS12b`)

**Context1:** Jabbed with a thumbtack, the right slab is thin glass and the left slab is thick modeling clay.

**Context2:** Jabbed with a thumbtack, the left slab is thin glass and the right slab is thick modeling clay.

**Target1:** The left slab admits the pin.

**Target2:** The right slab admits the pin.

Review: 18w / 18w; 6w / 6w. Grid `HS12` conflicting mention-order twin of `HS12b`, preserving every word while naming thick modeling clay second.

### HS12g (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `knife_chop_thick_butter_vs_thin_ceramic` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS12c` | parent=`HS12c`)

**Context1:** Jonah chops a kitchen knife down onto a thick layer of cold butter.

**Context2:** Jonah chops a kitchen knife down onto a thin layer of ceramic.

**Target1:** The knife cuts deep inside.

**Target2:** The knife halts on top.

Review: 13w / 12w; 5w / 5w. Matched target-synonym twin of `HS12c` holding contexts fixed.

### HS12h (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `skewer_thick_putty_vs_thin_slate_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`HS12d` | parent=`HS12d`)

**Context1:** Stabbed with a wooden skewer, the front pad is thick putty and the back pad is thin slate.

**Context2:** Stabbed with a wooden skewer, the back pad is thick putty and the front pad is thin slate.

**Target1:** The back pad blocks the skewer.

**Target2:** The front pad blocks the skewer.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `HS12d` querying which pad blocks the skewer.

### HS12i (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `paring_knife_thick_soap_vs_thin_ceramic` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A paring knife pushes down onto a thick soap bar.

**Context2:** A paring knife pushes down onto a thin ceramic bar.

**Target1:** The blade cuts into the bar.

**Target2:** The blade halts on the top.

Review: 10w / 10w; 6w / 6w. Thickness-vs-cutting dissociation contrasting thick cuttable soap bar vs thin hard ceramic bar.

### HS12j (skill=`hardness_and_surface_dissociation` | sub=`thickness_cue_vs_surface_penetration` | `brass_stamp_thick_wax_vs_thin_granite` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A brass stamp bears down onto a thick slab of soft wax.

**Context2:** A brass stamp bears down onto a thin slab of granite.

**Target1:** The slab holds a sunken print.

**Target2:** The slab keeps a level face.

Review: 12w / 11w; 6w / 6w. Thickness-vs-indentation dissociation contrasting thick soft wax vs thin hard granite.
